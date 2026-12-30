# collection: light delivered to a detector, tissue phantoms and scattered light

## Scope
`c.collection` `c.ray_export` `c.tissue_scattering` `c.scattered_collection` `c.scattered_flux` `c.scattered_rays_at` `c.scattered_paths`
`c.phantom_footprint` `c.collection_scene` `c.collection_trace` `c.collection_problem` `c.collection_bounds` `c.collection_search`
`c.collection_triples` `c.collection_growth` `c.collection_sizes` `c.collection_into_guide` `c.collection_results` `c.detector_window` `c.collection_build_errors` `c.collection_photons` `c.bench_tolerances` `c.collection_builds` `c.collection_words` `c.collection_phantom` (the light collection search, #593 recipe A). Phantom settings on the design (`c.phantom_settings`) are bench.md.
Tests: unit `test_collection` `test_tissue_scattering` `test_ray_export` `test_scattered_collection`
`test_scattered_rays_at` `test_scattered_paths` `test_phantom_footprint` `test_collection_search` `test_collection_growth` `test_collection_clear_aperture` `test_collection_phantom` `test_collection_first_lens` `test_collection_into_guide`.

## Map
- The housing of a named detector (`c.detector_parts`, bench.md) cuts what is delivered here, in `phantom_footprint` and in
  `scattered_collection` (loss `DETECTOR_HOUSING`): what it stops never reaches the IP, in the count at the image plane as in
  `phantom_footprint`'s arrivals.
- `c.collection` (#301): `compute_collection` -> `CollectionResult` ("Light delivered"): of the light the
  objective collects from the object field, the share reaching the detector (else the IP, inside its clear opening).
  Object = disc of radius of the farthest `ObjectPoint`, sunflower by area (`disc_points`); isotropic emitter, rays even
  in solid angle on a cap (`cap_directions`) a margin beyond the widest collected ray (`acceptance_cap_deg` probe;
  widened if the sampling collects at the cap's edge). Objective = elements up to the back aperture
  (`objective_element_index`), else the first element; collected = still going after its last surface. Rays leaving the
  objective are kept per objective (`_kept_result`, `KEPT_RESULTS`): a downstream edit traces only the rest
  (a reversed black box costs ~70 us/ray). Glass and coatings behind the objective (#540): each ray's reflection at
  each face at its own angle and absorption along its own path (`c.ray_losses.RayLosses` in `_behind_objective`,
  `_Traced.passed`), times the black boxes and polarisation of `compute_transmission` (central ray of the fld nearest the axis, `leave_out` = `uncounted_elements`; kept as
  `WavelengthCollection.glass_behind`, head-on): `transmission` = mean over the delivered rays, `transmission_range` /
  `delivered_range` = least and most by how a maker's coating does at an angle, shown beside the share where >= `RANGE_SHOWN`
  (`range_matters`, `r.collection_report.delivered_text`); `transmission` = the head-on total x `angle_share` x `path_share`. A light guide
  with no back aperture marked has no objective (`is_of_all_light`): the share is of all the light it sends, what misses the first
  lens is a loss under its name, and that lens's losses count too (`uncounted_elements` empty; its faces traced in `_through_objective`, `_ObjectiveRays.passed`, in the kept key). NaN -> geometric only,
  `transmission_included`. `REPLICATES` samplings, each turned and shifted at random (randomised QMC: a turn alone
  left a round system's on-axis field with an uncertainty of 0) -> `standard_error`; rays outside a black box's fit
  (`BlackBoxInteraction.outside_fit`): behind the objective a loss "<box> (outside the beam it was fitted to)"
  (`OUTSIDE_FIT`), in it `WavelengthCollection.outside_fit` and a note; per wavelength (`WavelengthCollection`, `losses` by element),
  headline = mean. `collected_of_all` (of 4 pi) is API-only. Refused with scanning mirrors part way along the
  path (`scanners.COLLECTION_REASON`, #388): its rays carry no scan angles; so is every phantom analysis
  (`phantom_unavailable_reason` starts from it). Front ends: `r.collection_report`, `g.collection_readout`,
  `r.comparison_metrics` row, `get_light_delivered`, `Bench.light_delivered`.
- **The light collection search** (#593 recipe A; in the search window by `c.collection_adapter`, bench.md): which catalogue lenses put most of a light guide's light on a
  detector, through cage cubes. Front ends: `Bench.find_collection_lenses` (`raycrafter.collection_search_methods`; a design is opened with
  `Bench.open_found_design`, as a tube lens), MCP `start_collection_search` `collection_search_status` `collection_search_result`
  `finish_collection_search` `cancel_collection_search` (`m.collection_search_tools`, `ct.collection_search_jobs` +
  `ct.collection_search_worker`: a `BackgroundJobs` kind; stop = a file, as the gap search; every design saved as a project, opened with
  `load_project`). Pipeline:
  - `c.collection_scene`: `CollectionScene` (plain frozen dataclasses: `GuideSource`, parts = `LensSlot` | `CageCube` | `GlassCube` in
    order, `DetectorChoice` by part or size, `clearance_mm` 2, `free_space_mm` at `free_space_at` (`FREE_PLACES`: beside the first or last cube, or before the detector; all code takes a gap's least air from `air_behind_mm`, `air_in_front_mm`, `air_to_detector_mm`), no pulse limit (it does not matter for collected light), `wavelengths_nm`, `suppliers`, `preferred_supplier` + `preference_margin_points`,
    `longest_mm`); `recipe_a(...)` makes the usual ones; `check_scene` refuses with a plain reason (1 or 5+ slots, a cube first or
    last, a glass cube, a dichroic passed (tilted plate), a medium, unknown parts and suppliers, values that are no numbers); `cube_choices` names every `ANY_CUBE` (all of
    one cage size); `ceiling` = size x NA the detector takes through its housing over the guide's (`detector_samples`);
    `scene_to_plain` / `scene_from_plain` (JSON; parts carry `kind`). A lens slot's default diameters = what fits the cubes' cage
    (`CAGE_LENS_MM`). `any_placing` (off; `recipe_a` sets it for 3 and 4 lenses): the slots may stand in any order among the cubes, `placings(scene)`
    (itself first; slots and cubes keep their order, a lens first and last); `with_one_less` = the scenes a placing is grown from; `placing_text`.
  - `c.collection_trace`: numba kernels (compiled on first use, cached on disk; numba comes with Optiland). A design = one row of
    `LensData` per slot + gaps `[guide-lens 1, lens 1-spacer, spacer-lens 2, ..., last lens-detector]` (2 x slots; a *spacer* = the
    unfolded openings of the cubes between two slots, maybe none). Per ray: rims, cube openings (`PathData`, outline per degree),
    housing rims, and a weight: each face's reflectance at the ray's own angle from a table over the cosine
    (`face_reflection.face_reflectance`, 3 variants) and absorption along its own path. `scores`, `refine` (compass search; moves
    from `gap_moves`: the two gaps at a spacer move together), `light_past` / `most_light_past`
    (one lens + one spacer, for bounds). The kernels release the GIL. `colours_in_turn` = which wavelength each ray has: shuffled, as a Sobol set
    follows a pattern (simply in turn, one of four wavelengths got only the core's inner half). `NO_LOSSES` = geometry only.
  - `c.collection_problem`: `prepare(scene)` -> `Prepared` (plain arrays, shared by the threads; a *row* = a lens one way round; one part per shape of
    `c.lens_shapes`, the preferred supplier's where it sells the shape; none no longer sold; `least_gaps` = clearance from the glass's furthest point, not
    the vertex); `lenses` pass light only inside the clear apertures (**in a mount**: `c.clear_aperture.clear_diameter_in_mount` = stated, else
    where the file stops light, else 90 % of the diameter with a note, `LensRow.clear_aperture_note`; one value for all faces, as the catalogue has):
    every score, bound, table and tuning uses them; `whole_glass` = the same out to the glass's edge (**through the whole glass**: what
    `collection` gives on the opened design), only listed. `pair_starts` (first-order imaging at several magnifications + random), `evaluate` (starts scored, best refined;
    256 rays, soft detector edge `SOFT_EDGE_MM`), `true_scores` (4096 other rays, sharp edge: what designs are RANKED by. The 256-ray score
    is 1 to 5 points too high, as the gaps are fitted to those rays: never compare it with a bound).
  - `c.collection_bounds`: first lens = most light left behind it and the first spacer over its distance from the guide; last lens =
    the same backwards from the detector x size x NA ratio; both with that lens's real losses, the other lens at
    `Prepared.most_passed` (each face at its least reflectance, no absorption). Every distance is covered, not only
    those tried (`most_light_past`: rays that pass at either end of a stretch, added up); what is left is the rays' sampling error,
    `RAY_ERROR` 0.005 (1024 rays forwards, 16384 backwards, against 16384 / 65536). First order and sampled, so **not a proof**: the user
    reads "our upper bound", never "proven".
  - `c.collection_search`: `search_collection(scene, progress, stop, threads, time_limit_s)` -> `SearchOutcome`. Two lenses: pairs
    in `trial_order` (a batch of the very highest bounds, then by bound to a tenth and a designer's liking), dropped once their bound < the tenth best + `HARDLY_BETTER` (0.2 points: behind a small guide thousands of bounds equal the best); `complete` when none is left.
    With no cube between them (only then) hardly a pair has a low bound (425,000 of 787,000 to search): after `SEARCHED_ALL` pairs one gets a
    `first_look` (its starts, 64 rays) and is passed over below `LEAST_LOOK` of the tenth best (`looked_up`): 15 minutes became about 5. No bound: the
    statement, the window and the JSON (`complete_explained`) say that one of these may still belong to the ten. The same result for any number of threads
    (`BATCH` pairs at a time in all; a pair's random starts are its own, whatever pairs are with it). A pair that brings `ALL_THROUGH` of
    what its glass lets through is not tried again (a small guide has thousands).
    `Workers` = a pool of threads (NOT processes: those ran a script with no main guard again, and outlived a cancelled job). Three lenses -> `c.collection_triples.search_triples`: outer
    lenses by their bounds (12 x 16; `outer_lenses=`), each last lens a look-up table per wavelength (radius, slope along, slope across), every
    middle lens looked up without losses, the best refined with the true score until the ten best are quiet: never `complete`. It sees only the placing the scene gives.
  - `c.collection_growth.search_growing` (3 lenses after the sift, whose leaders it starts from, so never worse; 4 and 5 lenses alone): a `_Pool` of designs for each
    placing, those with fewer lenses first. A *change* = every catalogue lens looked up in one slot of a design (`_look_up`: 16 choices of the two gaps beside it x 11 detector
    distances, 128 rays, real losses), the best 32 refined roughly, 12 in full. `_grow_into` adds a lens to the `WIDTH` best designs with one fewer that differ in two
    lenses or more, also with the first lens nearer the guide (`NEARER`: another basin, 2 points); `_settle` changes one lens of the best designs until none is left; a placing `HOPELESS`
    behind another of as many lenses once first settled (width 1) is left. Three lenses with a cube between each two also begin from the table sift (`_sift_into`: 5 points); five with room for 2 + 1 + 2 also from fronts and backs of the best with four (`_join_halves`). Every placing asked for = one `SearchOutcome.prepared` (`collection_problem.placed`: same rows,
    other path), so `Candidate.choice` says cubes AND placing; `SearchOutcome.placings` = the best of each. Stop between pieces of work, a second or less.
  - `c.collection_results`: `finish(outcome)` -> `CollectionSearchResult`: each leading pair's gaps searched twice more (random starts near and far:
    a pair can have a compact and a spread-out arrangement a point apart), the best 14 re-tuned on 4096 rays (edge ever sharper), scored
    on 16384 with the 3 coating variants (in a mount: `score`, `score_range`, JSON `delivered_in_mount`; then through the whole glass: `whole_glass_score`, `delivered_through_whole_glass`), `first_try` (the same ACL condenser twice, steep sides facing; a
    biconvex f 25-50 between for three; one of `designs` if the search lists the same lenses, with the better gaps: `first_try_is_listed`), `design_state` (guide + lenses + cage-cube instruments + detector), `collection`'s check
    (`checked`, through the whole glass), `in_order` (`rank`: within `SAME_SHARE` = 1 point of the best of the tie, coatings as assumed for both, so no chains and
    overlapping coating ranges are NOT a tie; a tie is ordered by `FoundDesign.forgives`: what nine
    of ten simulated builds reach, `c.collection_builds`, for a guide's light too), `c.collection_words` `statement` (what was searched and what not; `complete`,
    `untried_at_most`), `result_to_plain`. Fewer lenses than asked for: `SearchOutcome.fewer` (the best few of each number, from the parents'
    pools), tuned and scored as the others, the best of each always listed; `by_lens_count` + `lens_count_advice` by `LIGHT_RULE`. A design's own order: `FoundDesign.scene.parts` / `parts_in_order` (never read the asked scene's for it); `placing_lines` = best of each order.
  - **A tissue phantom behind an objective as the source** (recipe B, `c.collection_phantom`): `phantom_source(OS, field_width_mm, room_mm, to_first_lens_mm)` ->
    `PhantomSource` (the bench up to the objective's back, as JSON text, so scenes stay hashable; the emitter a disc as wide as the scanned field;
    `Bench.phantom_light`; plain data `kind: "phantom"`, which the MCP tool fills from the design). What stands behind the objective is dropped; the objective =
    the marked back aperture, else a datasheet or ideal objective. `collection_problem.source_rays` hands out rays for either source. Photons:
    two sets of up to 2^17 at the objective's back (`_photons`), one for searching and ranking (every n-th along a Z-order curve: a third to a half less
    scatter than at random from 1,000 on, hardly less with 256; `MORE_PHOTONS` 2 x a guide's rays), the other for the figure given (`figure_rays`, all of it: 0.14 points at most) and for the
    centre (inner quarter of the radius) and edge (outer tenth) of the field. `_check` = `bench_figure` = `compute_scattered_collection`, 2^19 emitted, a third set.
    *Bound from the last lens*: a guide's light is even over size x NA, this is not (densest in the middle): `most_light_in(size x NA)` = the light in the
    fullest cells (rings x sines x turns), counted on the photons that fill them, so rather too high; `ceiling` is the same curve at the detector's size x NA.
    The bound forwards only counts rays; `PHOTON_ERROR` 0.015 in place of `RAY_ERROR`. Starts: `PHANTOM_STARTS` (the light of each angle meets on the
    detector, or the objective's back imaged there). One wavelength. A datasheet or ideal objective ends at its back aperture (`is_without_glass`), often inside the real housing: form and notes say so. Left out: the objective's own glass losses, light not even about the axis (in the bound only).
  - **The first lens behind an objective** (#616; the form has it, `collection_bench_form.TO_LENS`, 80 mm or where the bench's next lens stands):
    `PhantomSource.to_first_lens_mm` = exactly there (`first_reach_mm` 0: least and most of the first gap are one, in starts, bounds, look-ups and tuning alike;
    pairs also start with the objective's back imaged on the detector, `IMAGE_STARTS_MM`); None + `room_mm` = searched, for scripts. A slot in front of the first cube
    `stands_in_the_open`: diameters to `OPEN_LENS_MM` 50.9, focal lengths to 200. So a slot's lenses depend on its place: `Prepared.by_place`, read by `placed`.
    `c.collection_sizes`: the first lens's sizes (to 1", 30 mm, 1.5", 2"), each with its own best designs (`SearchOutcome.by_size`): designs with fewer lenses too (`fewer_by_size`, `_Growth._pool_of_size`); a stopped search gives no advice on size (`size_advice`). Pairs are dropped
    against the best of their size where that is less than the tenth best; more lenses: `_Growth._search_sizes` settles the best placing again for each size.
    The best of each is always listed (`with_each_size`: may make the list longer than ten); `by_first_lens_size` + `first_lens_advice`, `SearchReport.first_sizes` (second row of the
    window's strip). `into_first_lens` = the light inside its clear aperture. The dichroic in that space is not modelled; notes and window say so.
  - **Into a light guide behind an objective, no cube** (#616, `c.collection_into_guide`; scene from `collection_scene.into_guide`): the detector is a round
    `DetectorChoice(size_mm, numerical_aperture)`; `detector[3]` of the trace is its steepest slope, and `detector_samples` / `ceiling` keep to it; an opened design has
    `Detector.acceptance_na`. One lens: every lens x a 1-D search of the guide's distance, complete. `images_back` (4f pair): needs `to_first_lens_mm`; the guide always stands
    in the pair's first-order image of the objective's back (`gaps_at_image`), so one gap is free; every pair looked at with 8 photons, the best tenth of each size of first lens
    with 64, the best 400 of each size searched (`tuned_at_image`, also the final tuning). Not proven best: `complete` False, no bound left (nan). No `by_lens_count`, no first try.
    Form `collection_bench_form.into_guide_form` (`PHANTOM_INTO_GUIDE`), one card with the detector's (`PATHS`); `is_into_guide(values)`.
  - **Another score or source** (recipes C to E): the loop, the dropping, the workers, stop and statement need only a prepared
    task, a bound per pair and a function scoring a batch; `Rays` may be any ray set with weights.
  - **Checks on the full catalogue** are scripts (minutes each; results in evaluation#318 Jobs 26 B, 27 and 30): the eight scenes of Job 26 A,
    the bound on 2,600 random and 400 leading pairs per kind of scene (nine; `BOUND_CHECKS`: count anew when the score changes), the fast score against `collection` on 30 designs.
- `c.ray_export` (tissue-phantom plan WP2, #15 of 2p_tissue_phantom; Qt-free; tool `export_scattered_rays`, `Bench.export_scattered_rays`):
  `export_scattered_rays(state, phantom, emitter, path, format, where="tissue_top"|"oba", photons, seed)`: one Stage A run
  (one replicate, photons rounded up to a power of two) written with seed, phantom and emitter in the metadata; `oba` = the
  same run's rays after the objective's last surface (`phantom_objective_rays`), z from the OBA plane (`oba_z_mm` in the
  metadata; bench z in float32 lost the step back), `scatter_count` -1; `tissue_top` metadata adds `coverslip` (None
  for none) and `layers_above` (`ObjectiveTrace.top`). `checked_path`: suffix per `FORMAT_SUFFIXES`, folder
  exists, both before the Monte Carlo; an `OSError` becomes a `ValueError`.
  `write_escaped_photons(EscapedPhotons, path, format="npz"|"csv"|"zemax_dat", metadata, wavelength_nm, step_back_mm=1e-6)` writes the Stage A rays at the tissue top (x, y, z = 0 in mm, normalised L M N **in the tissue**, N > 0 up, nothing refracted); `read_escaped_photons(path)` -> `RayFile` (`.sdf` and `.dat` both read; identifier 1010 or 8675309). npz = arrays + `metadata_json`; csv = `# {json}` line + columns (`scatter_count` kept); `zemax_dat` = OpticStudio NSC Source File (binary, little-endian, layout confirmed by pyspeos, optical-automation and TM25RaySetTools): 208-byte header (identifier 1010, NbrRays, 100-byte description with the escaped fraction and "set Power", wavelength um, units MM = 4) then float32 x y z l m n flux (flux-only, 1/emitted W; no scatter_count). `.dat` rays are stepped back `step_back_mm` along their directions into the tissue (z < 0), so they cross the top in Zemax. Zemax side (WP6 Z2): OpticStudio ignores the header fluxes and wavelength and normalises per-ray flux, so set the source's Power to `metadata["zemax_source_power_w"]` (= `source_power_w`, the escaped share of 1 W) and Wavenumber to the phantom's; run with ray splitting OFF and Use Polarization OFF (Stage A already applied Fresnel/TIR at the top and the flat layers above). Still to check: Rob loads a file in OpticStudio.
- `c.tissue_scattering` (tissue-phantom plan WP1, issues #10 #11 of 2p_tissue_phantom; Qt-free, numpy + scipy Sobol,
  used by `c.scattered_collection`): Monte Carlo of photons in a scattering box (Stage A, before the collection optics).
  `escaping_photons(TissuePhantom, Emitter, photons, *, layers_above, seed, sampler, max_events)` ->
  `EscapedPhotons`: the photons that left by the top (`x_mm` `y_mm` from the box centre, `L` `M` `N` in the tissue,
  N > 0 up, `scatter_count`, `origin_x_mm` `origin_y_mm` where each was emitted, #339) and the fates (`fates`: `escaped_top` `lost_side` `lost_bottom` `absorbed` `event_cap`,
  summing to `emitted`; `reflected_back` counts returns from the top, including those then lost past the box edge, an event not a fate). Depth runs down from the
  top, `Emitter.depth_um` is the emitter's top face. Presets `ZINTER_2011_LS50`, `ZINTER_2011_LS75`, `ZINTER_2011_LS100`, `NON_SCATTERING` (all at 520 nm). `scaled_to_wavelength(phantom, wavelength_nm)` (#37): mu_s' x (lambda/520)^-1.611 (Jacques 2013 Table 2, brain), g, n, l_a held, 400-1300 nm else ValueError, name says "scaled to ... nm".
  Equal-weight photons: absorption is an event (`absorption_length_um`), so the escapers count as rays. Vectorised over
  photons with the active set compacted each event; `max_events` cap warns. Top surface: `through_layers` walks each
  photon through the flat layers above (`layers_above` = (n, thickness mm) from the tissue up, the last = medium in
  front of the objective, its thickness unused) as analogue MC: `fresnel_reflectance` (mean of s and p, 1 at TIR) at each
  face, incoherent; escaped on entering the last layer; light sent back re-enters the tissue shifted 2 x its downward
  runs (`LayersOutcome`; past the box edge -> `lost_side`), escaped `x_mm` `y_mm` shifted the same (a straight path then
  leaves where it did). TIR at the lowest index comes out of it (#32 of 2p_tissue_phantom: the coverslip's back face;
  one layer = the old single face, bit for bit). `TissuePhantom.fresnel` False drops only the partial
  reflection (faces reflect only at TIR) (Zemax: `fresnel=True` = splitting ON + Use Polarization ON, `fresnel=False` = splitting OFF + polarization OFF; splitting off with polarization on is not used; confirmed by Z1, 2p_tissue_phantom #32); sides and bottom lose photons
  (`box_mm` z = thickness gives a slab: `lost_bottom` is the transmittance). Sampling: `henyey_greenstein_cosine`
  (g = 0 limit), `scatter_direction` (MCML update, special case above `_NEAR_AXIS` = MCML's COSZERO), `free_path_mm`.
  Emission uses a scrambled Sobol (`Emitter` shape `box` / `disc`; `pencil` is the MCML test source, normal
  incidence), transport `default_rng`, both spawned from `seed`. Timing (5e5 photons, l_s 48.95 um, 10 mm box,
  Mac): about 3, 8 and 11 s at depths 0, 600 and 1200 um. Checked against van de Hulst (1980) Table 35 slab
  values R 0.09739, T 0.66096 (`test_mcml_slab_benchmark`).
- `c.scattered_collection` (WP3, 2p_tissue_phantom #17 #18; tool `get_scattered_collection`, `Bench.scattered_collection`, on the
  design's phantom and emitter, `c.phantom_settings`): Stage B.
  `compute_scattered_collection(state, phantom, emitter, depths_um, photons, replicates, seed)` -> `ScatteredCollection`
  (phantom and emitter passed in, not read from OS; `photons` = total per depth, each replicate rounded up to a power
  of two, `photons_per_replicate`). `tissue_top`: first window within `COVERSLIP_GAP_MM` of the SP = coverslip (top =
  its front); else top = SP (a farther window is noted, not a coverslip). `TissueTop.layers_above` (`_flat_layers`):
  coverslip else SP gap, then the leading windows' glass and the gaps behind them up to the objective's front, equal
  neighbours merged; under a coverslip a SP gap of another index than the tissue's (`tissue_top`'s `tissue_index`, beyond
  `TISSUE_INDEX_TOLERANCE`) comes first with no thickness, as `_launched` refracts into it; `_stage_a`'s key leaves out
  the last layer's thickness (moving the objective reuses Stage A). Stage A reflects at all their faces (#25 air behind a Cousa coverslip, #32 the glass/water face);
  Stage B traces them geometrically, so nothing counts twice. No coverslip: the SP gap's medium is the single layer
  (Rob 261208). SP gap = tissue (`source_gap_holds_tissue`: still `OS.source_gap_tissue`, the medium
  `set_tissue_phantom` put there; with none recorded, exactly `phantom_medium(phantom)`; never by index or kind) with no coverslip -> refused
  (`phantom_unavailable_reason`). `coverslip_element`. No back
  aperture marked -> `_with_objective` marks the first non-window element on a copy (never the coverslip), noted.
  Photons refracted (Snell) into the SP gap's medium, stepped back to the SP (as `field_launch.rays_through_reference`); lost before
  the objective -> `escape["trapped_tir_above_tissue"]` (NaN direction) or `["lost_at_coverslip_rim"]`. OFA = front
  surface of `objective_front_element`. `phantom_objective_rays` (per depth; only rays at the OBA kept, with counts)
  and `_stage_a` runs are kept in the module's own `_kept` (`_KeptByBytes`, LRU within `KEPT_BYTES` = 1 GB, ~30 MB a
  depth at 5e5 photons), not `collection._kept_result`. `objective_trace`: one run, every photon (uncached, for
  inspection). Downstream `collection._behind_objective` unchanged on a copy with elements renamed by index
  (`_numbered`); `lost_at` -> cumulative `PlaceArrival`s (OFA, OBA, "<name> (element i)" behind, `IMAGE_PLANE`,
  `DETECTOR`), of emitted and of OBA, SE from replicates: photons counted (geometric). `PlaceArrival.with_losses`
  (`c.scattered_flux.PlaceFlux`, #540): the same light less the glass and coating losses behind the objective, per photon at
  each face (`_Traced.passed_by_element`, `_stopped_at` -> `place_fluxes`), black boxes and polarisation along the central ray at the phantom's
  wavelength, cumulative per place (`CentralShares.up_to`); NaN in front of the OBA and where unknown
  (`DepthCollection.losses_reason`); `DepthCollection.last_share` is what the footer and the report's tile show. Traced
  at `phantom.wavelength_nm`. Ballistic against scattered (`KindStats`, #336 #339): per kind the survival at each
  place, and the focus, measured about the ideal image of each photon's own emission point: at each plane behind the image
  plane position = A * emission point + b is fitted to the ballistic photons and the blur is the residual (RMS and
  EE50; ballistic best focus = RMS minimum, scattered = EE50 minimum where wings dominate the RMS); the emitter's size does
  not count. Replicates pool in every share (the standard errors come from their spread). Tests: the sequential
  through-focus of a point at the emitter's depth, with the NA the objective takes.
- `c.scattered_rays_at` (WP3, 2p_tissue_phantom #19; tool `get_scattered_rays_at`, `Bench.scattered_rays_at`):
  `scattered_rays_at(state, phantom, emitter, depth_um, *, z_mm | element, aperture_diameters_mm, photons, replicates,
  seed, oba_radius_mm_override, angle_edges_deg, radius_edges_mm)` -> `RaysAtPlane` (Fig. 5b). Takes the rays at the OBA that
  `c.scattered_collection.phantom_objective_rays` keeps (same `_kept`: a sweep of planes or apertures at one depth costs
  no new Monte Carlo), carries them straight (nothing between the OBA and the plane is traced; a note names it) to a
  plane (a bench z, or the front of an element by index or name; in front of the OBA -> `ValueError`). Gives per
  diameter `ApertureFraction` (share of the rays at the OBA inside the centred circle, SE across replicates, and the
  paper's `theta_f_deg` from `aperture_theta_f_deg`: tan = (D/2 - r_OBA)/distance, 2.89 and 10.14 deg for Ø23 and Ø38 at
  58.45 mm with r_OBA 8.55 mm), and `Histogram`s of the angle to the axis and of the radius at the plane (shares of the
  rays at the OBA), on fixed bins (angle 0-90 deg in 1 deg steps; radius 0 to the larger of the largest aperture's and the
  OBA's radius; `angle_edges_deg` / `radius_edges_mm` override) so depths overlay; a replicate with no rays -> NaN and a
  note. r_OBA = `oba_radius_mm` (clear radius of the objective's last surface: an aperture's own; a lens's is not its
  pupil's, noted, give the override; an open back aperture has none -> theta_f NaN and a note). The OBA is at the
  objective's `back_z` here and in `c.scattered_collection` (`PlaceArrival`). `element=` plane = the element's `z`. Pure helpers `plane_positions`, `plane_statistics` take any rays.
- `c.phantom_footprint` (window's footprint diagram and Detector tab with a phantom): `phantom_on_surface(state, phantom,
  emitter, FootprintSurface, photons, replicates, seed)` -> `PhantomOnSurface` (every photon reaching one surface of
  `footprint_surfaces`, pooled replicates; `inside` its clear aperture; on the image plane `delivered` = detector/opening/NA as
  `c.collection`; `fraction_arriving` / `_inside` / `_delivered` of emitted). Behind the objective: the kept OBA rays traced
  on; in or in front of it: Stage A (kept) launched (`scattered_collection._launched`) and traced from the SP; open
  aperture: carried straight. Shares equal `PlaceArrival`'s (test). `density_image` (2D histogram, shares of emitted,
  `density_bins` ~ sqrt(n)/2 in 21-81), `view_half_width_mm` (99th-percentile reach, capped at 2 aperture radii),
  `design_phantom_on_surface`. GUI `g.phantom_density`.
- `c.scattered_paths` (demo 261209; no OM wrapper: only `g.scattered_light` uses it, on a copy of the OS in a thread):
  `compute_scattered_paths(state, phantom, emitter, fraction=0.9, sample_rays=100)` -> `ScatteredPaths`: the default
  sampling's Stage A runs (`_stage_a`, shared with `phantom_objective_rays`), launched (`_launched`) and traced through
  the whole design surface by surface keeping positions. Envelope `z_mm`/`radius_mm`/`going`: radius holding `fraction`
  of the photons going, up to the OBA only the collected ones; `STEPS_PER_GAP` points a gap (straight lines, z = median).
  `ray_z_mm`/`ray_y_mm` (surfaces x rays, NaN after a stop; the `SAMPLE_RAYS` are stratified by where each photon stops, `MIN_RAYS_PER_FATE` a fate, so the sample over-represents rare fates: where light goes, not how much, #333); `AngleHistogram`s `leaving_tissue` (in the tissue, 1 deg)
  and `leaving_objective` (after the objective's last surface, 0.25 deg; 4 bins = `scattered_rays_at`'s 1 deg, Fig. 5b);
  `acceptance_deg` (axis fan from the tissue top, 0.1 deg steps). A folded path is given straight on; at a mirror the radius is on the plane
  through its middle (`_on_plane`), not on the tilted face.

## Log
In `log/collection.md`: read it only before changing or reversing a decision; add new entries there.
- **Simulated builds of a path behind a phantom** (the light guide's search still has room for error): `c.collection_build_errors` `BuildErrors`
  (limits, form values `build_*`, words; in `scene.build_errors`), `c.collection_photons` `Traced` (photons through a bench, counted on a detector),
  `c.collection_builds` `BuildablePath`, `simulated` (200 builds; as placed, and adjusting the detector in x, y and z within 2 mm and its housing), `one_at_a_time`,
  `curve`, `where_light_goes`. Draws come from a fixed seed and the part's role: the page repeats the list's figures. `FoundDesign.builds`; ties are
  ordered by `at_least` (nine builds in ten). A user's own path gets the same. Tests `test_collection_builds`.
  `Builds.along/across/moves`, `reaches(way)`: the same builds with the detector moved along the axis, across it or both;
  `scene.detector_moves` (form row, starts at nothing) says which one the designs are ordered by.
- `c.bench_tolerances` (#611): `judged_by(state)`: image, light or parallel; `scene_of_bench`: the bench's own light and detector as a
  `CollectionScene`. `r.bench_tolerance` `light_report`, `parallel_report`: the comparison page for one design (`own_notes`), made in
  the tolerance worker. `g.light_tolerance_dialog` asks for the limits. Agents' `run_tolerance_analysis` still does images only. Tests `test_bench_tolerances`.
- **A detector's own window** (`detector_parts.json` `window`, `DetectorHousing.window`; the PDA45 has one, its coating assumed): `c.detector_window`. In
  the trace it is in `PathData.detector` (`_through_window`, `_on_detector(detector, variant, ...)`; callers give where the ray would land WITHOUT it), so
  every design has the same one; `BuildablePath` and the judging of a user's design take it off the bench first (`without_window`, `is_own_window`).
  `design_state` puts it on the bench as an ordinary element. `is_own_window`: by its label, within `NEAR_ITS_SEAT_MM` of its seat, or in the housing. Tests `test_detector_window`.
