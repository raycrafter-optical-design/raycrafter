# catalog: lens catalogues, lens selection, user parts

## Scope
`l.catalog` `l.vendors` `l.thorlabs` `l.thorlabs_apertures` `l.outside_sizes` `l.edmund_optics` `l.other` `l.cousa` `l.whitebox` `l.selection` `l.scanners`
`l.off_axis_parabolas` `l.mirrors` `l.polarisation_parts` (`scripts/make_polarisation_catalogue.py`, `polarisation_parts.json.gz`)
`l/data/` (packaged `thorlabs.json.gz`, `edmund_optics.json.gz`, `other.json.gz`,
`whitebox.json.gz`, `scanners.json.gz`, `off_axis_parabolas.json.gz`, `edmund_mirrors.json.gz`), `scripts/measure_scanners.py`, `scripts/data/scanners.json`,
`scripts/make_oap_catalogue.py`, `scripts/make_mirror_catalogue.py`,
`c.lens_support` `c.lens_file_reader` `c.lens_shapes` `c.lens_shape_arrays` `c.oriented_lenses` `c.fast_trace` `c.search_pupil` `c.lens_search` `c.searched_design` `c.found_on_bench` `c.tube_lens_request` `c.tube_lens_result` `c.tube_lens_distance` `c.tube_lens_search` `c.mounting_loss` `c.scan_lens_task` `c.scan_lens_combinations` `c.scan_lens_growth` `c.scan_lens_measures` `c.scan_lens_request` `c.scan_lens_result` `c.scan_lens_search` `c.search_limits` `c.build_model` `c.quick_builds` `c.adjustments` `c.lens_counts` `c.search_finish` `c.expander_task` `c.expander_combinations` `c.expander_measures` `c.expander_request` `c.expander_result` `c.expander_search` `c.diode_windows` `c.user_parts` `c.singlet_design` `c.mirror_design` `c.oap_parts` `c.parts_list`, `scripts/make_catalogs.py`.
Tests: unit `test_discontinued` `test_oap_catalogue` (#481: every part's RFL = 2 f_p / (1 + cos theta) and its vendor's stated size,
MPD129 / MPD269 equal the Zemax-matched imports, a placed part equals the Mirror tool's mirror with
the tag, search, `add_mirror(part_number=)`, editing the shape is refused, project and user-part round trips)
`test_mirror_catalogue` (#534: counts per family, f = R / 2 and its sign against Edmund's stated f, every
parabola on axis and off traced to a point, placing, refusals, project, user-part and ZMX round trips)
`test_scanner_catalogue` (#451: loads, pairs, angle conversions against datasheet
figures, outlines against the CSV extents, convexity) `test_lenscatalog` `test_thorlabs_clear_apertures` `test_lens_sizes` (#145) `test_cylinder_catalogue` (#365: the vendors' cylinders read with
their power in y, EFL against the vendor's and R / (n - 1), rectangle from `SQAP`, 90 deg swaps
the sections, not matched to a round lens on import, ZMX and project round trips, a replacement
keeps the turn) `test_coma_corrector` (#397: lens-vault's EFL, coma and on-axis
wavefront behind its paraboloid) `test_lens_support` `test_diode_windows` (#144: which parts, the locked assembly, the lens for scripts and replacement, traced as the whole file, edited window, ZMX round trip) `test_lens_selection` `test_part_metadata`
`test_user_parts` `test_instrument_parts` `test_singlet_design` (#368: f against the thick-lens formula and the trace,
best form, third-order spherical aberration, asphere) `test_mirror_design` (#368: R = 2 f, no OAP face, a placed paraboloid's point focus, a sphere's spherical aberration) `test_oriented_lenses` `test_fast_trace` `test_lens_search` `test_tube_lens_request` `test_tube_lens_search` (#593 recipe E, on `tests/small_lens_table.py`: a dozen lenses, seconds) `test_lens_shapes` (#593: counts, merged parts trace alike, arrays against OL, coatings, refused glasses) `test_catalogue_model_glass` (#144: Zemax's index on the bench, f, project and
ZMX round trips, transmission);
gui `test_lens_browser` `test_custom_parts` `test_oap_catalogue` (the drawer lists and places an OAP and an on-axis mirror). A test checks the catalogue is in the wheel (dev.md).

## Map
- `c.parts_list` (#594): `parts_list(state, catalog)` -> `PartsList` (`OrderRow`, `OtherRow`): what to buy
  for a design. `FAMILY_NAMES` (catalogue family -> one part's name: add each new family),
  `printed_number` (Edmund's five digits as `#NN-NNN`), `LINK_PATTERNS` (supplier -> page address): add one only after
  opening it for three parts of that supplier. Unmatched lenses are equal by their glass, either way round
  (`_glass_shape`); a cage cube's optic has the size the cube takes, not the traced one. `table_rows`, `tab_separated_text`, `csv_text`: what the window copies and saves. The
  catalogue names no replacement, so `OrderRow.replacement` is None. Tests `test_parts_list`,
  gui `test_parts_list_window`.
- `l.catalog`: `CatalogEntry` (incl. coating reflectances; for a design whose source states
  them, `numerical_aperture`, `working_distance_mm`, `immersion`, `apertures_derived`, `notes`,
  #318; `provenance`, one of `PROVENANCE_MEANINGS`: the fidelity tier of a design, below);
  `LensCatalog` (all vendors, looked up by part number and optional vendor);
  `read_packaged_catalog`; category constants (`ACHROMATS`, `SPHERICAL_LENSES`, `UNCOATED`, ...).
  `CatalogEntry.rectangle_mm` (width, height from the file's `SQAP`, written by the build; a
  rectangle's `semi_aperture` is half its height, `outer_diameter_mm` the glass's longer side).
  `discontinued` (absent in a record means still sold): a part its maker no longer
  sells, listed as `DISCONTINUED`; set by `l.thorlabs` and `l.edmund_optics` from the record,
  asked of a part on the bench with `l.vendors.is_discontinued`. Shown by the lens browser (Type
  column and tooltip), the bench list, the name tag, `search_lenses` / `get_lens` / `get_design`
  and `ElementInfo`. Offered last: `search_catalog` (unless the query starts its part number;
  `search_lenses` counts them, `discontinued_matches`), `group_for_tree(current_first=True)` (a
  replacement), and the ZMX match of parts no comment names.
- `l.vendors`: `VENDORS` (the vendor modules); `load_catalog`, what OM, `Bench` and
  transmission load: read once and shared, so never change an entry.
- `l.thorlabs`, `l.edmund_optics`: the vendor modules: records -> `CatalogEntry` (coating,
  reflectance, category, mount), `exclusion_reason` (records left out whatever their shape),
  `load_lenses`.
- `l.other`: vendor "Other" (for testing): complete designs, in the categories
  `DESIGN_CATEGORIES`; the description stands in for the product family. Two inputs, merged:
  lens-designs.com (MIT, `LICENCE_NOTICE`) and lens-vault's patent objectives (#318; water, and one dry 10x whose `stated_immersion` is empty because its object is in air), whose
  `patent_objective` record gives the stated NA/WD/immersion, caveats, licence
  (`licence_notice`, per record) and `provenance` for `CatalogEntry` (`_stated_values`); and
  lens-vault's seventeen eyepieces (#386): ten from expired patents (US 4,286,844,
  US 4,747,675, US 1,159,233; `patent_eyepiece` record, with a licence) and seven generic classical
  forms (`generic_eyepiece`, provenance `generic`, no licence, no source named). Light enters from
  the eye side, the stop is the eye's pupil. The record gives provenance, notes (caveats + the
  field used, `_field_used_note`: lens-vault searched `clear_half_field_deg` and `eye_relief_mm` so
  that 95 % of the pupil passes, narrower than the stated field + a patent's licence) and
  `apertures_derived` (a generic record's key, else read from the caveats,
  `DERIVED_APERTURES_CAVEAT`): no NA/WD/immersion. And lens-vault's Ross-type coma corrector f/4
  (#397, category `COMA_CORRECTORS`; `coma_corrector` record: provenance `published-design`, no
  licence, no source named): lens-vault's file is the whole folded system (paraboloid = stop,
  corrector, image); `packaged_record` -> `corrector_lenses_record` ships the two lenses alone,
  unfolded (CURV and DISZ behind the mirror change sign), with no stop (`needs_own_stop` False),
  EFL the lenses' own (`c.lens_support.paraxial_focal_length_mm`). Notes (`_coma_corrector_values`):
  the mirror it needs and where it goes (first surface 52.5 mm before the focus, image 46.2 mm
  behind), then the caveats. `coma_correctors()` (cached): every record with a `coma_corrector` block as a
  `ComaCorrector` (entry, `design_f_ratio`, `to_mirror_focus_mm`, `back_focus_mm`); the Newtonian's
  "coma corrector" input offers them all (#411, bench.md), so a new one appears there by itself.
  `generic_eyepieces()` (cached): the seven generic eyepiece forms as `GenericEyepiece` (entry, `half_field_deg`,
  `eye_relief_mm`), which `c.eyepieces` scales (#419).
- `l.cousa`: the Cousa's real lenses, from Yu et al. 2024 (CC BY 4.0; source and licence in the entry's notes), vendor
  "Other", part number `PART_NUMBER` ("Cousa (published lenses)"). `is_cousa(part_number)` is how the rest of the
  code knows it. `PRESCRIPTION` is the paper's table with no digit changed; its last row is the housing's flat front
  face, kept as an opening (`OPENING_COMMENT`, `c.prescription`), so the working distance is the gap behind the lens.
  Its 10 mm stop is inside the first glass: `c.optic_apertures.PupilStop` (optics.md). Collar: `c.correction_collar`
  (bench.md). Its black box stays "Pacific Optica Cousa" in files and is listed as "Cousa (maker's black box)"
  (`whitebox.LISTED_NAMES`). Tests `test_cousa`: the paper's numbers and the box's rays.
- `l.whitebox` (`scan_mirror_distance_mm`: a scan lens box's scan mirror, in front of its body = its
  input plane, where the vendor file has its stop, #529; `short_name`: the name without its maker, for the stamp on the drawings; `BOX_TRANSMISSION` / `transmission`: a box's measured whole-box transmission, #289; `BOX_NUMERICAL_APERTURE` / `numerical_aperture`: its maker's NA (Cousa 0.5, Avocado 0.6), #595; `BOX_COLLAR_SETTING_MM` / `collar_setting_mm`: the glass and water its correction collar is fixed for, #595; `BOX_INPUT_STOP_MM` / `input_stop` / `input_stop_diameter_mm`: the vendor file's stop on a box's input plane, put on `surrogate(...)`, #294, optics.md): vendor "Whitebox" (#266; Rob's choice, 2026-12-05, "for now"): vendors'
  black-box lenses as fitted surrogates (`c.black_box`), listed by maker and part number
  ("Thorlabs LSM54-850"), category `SCAN_LENSES`, `TUBE_LENSES` (TL200-2P2; placed flipped, `is_usually_flipped`, log), or `MICROSCOPE_OBJECTIVES` for "Pacific Optica
  Cousa" (405-1300 nm in two fitted bands that meet at 780 nm, #299; EFL 20.01 mm at 920 nm).
  Rob agreed to ship the surrogates (fitted from vendors' black-box files; the evaluation repo
  keeps them out of git).
  `zmx_text` is empty: `c.placement.black_box_surfaces` makes the two flat surfaces from
  `body`. `surrogate(part_number)` (cached); `coating_range_nm` = the fitted wavelengths, `CatalogEntry.gaps_nm` the gaps between a surrogate's bands that do not meet (none for the packaged boxes; the browser's wavelength filter leaves a box out for a beam in one).
  Built by `package(folder)` from the evaluation's `blackbox_files/surrogates_range/*.json`,
  each named in `KNOWN_BLACK_BOXES` (maker, category, family). Fitted to (deg, beam radius mm): Avocado 14, 13 (two boxes of its maker's with the stop between them, fitted as one; its entrance pupil is 9.9 mm behind its front); Cousa 8.5, 13;
  FTH100-1064 24, 9; LSM04-BB 16, 5; LSM54-850 21, 6; SL50-2P2 16.5, 6; TL200-2P2 5, 16;
  LSM54-1050 24, 6 (the same optics as the LSM54-850 in Thorlabs' files: `SAME_OPTICS`, a
  search shows the two as one, `one_of_each`; its caveats are in `BOX_NOTES`,
  which becomes `CatalogEntry.notes`). The drawn size is fixed in
  `BOX_DRAWN_SEMI_APERTURE_MM`, not taken from the fit (log 261226).
  `EXPANDER_GROUPS` (#628): the two halves of a bought beam expander are packaged like boxes but left out of
  `load_lenses`; `expander_of`, `group_entry` (bench.md, `c.beam_expander_parts`). One file per expander
  (`beam_expander_*.json.gz`, 0.3 MB each), read when first used; `package_others` makes them with `--vendor Whitebox`.
- `l.selection`: filtering and grouping for the lens browser: `LensFilter`, `matches_search`,
  `search_catalog` (scripts and agents), vendors, coatings, |f| and diameter spans, tree order.
  Tree groups by `size_key` (a diameter, or a rectangle's width and height), labelled by
  `size_label` ("Ø 25.4 mm (1\")", "22 x 20 mm").
- `c.lens_support`: `unsupported_reason`: can RaCr model a lens file faithfully? (a plain
  cylinder, `TOROIDAL` flat in x-z, yes: `c.prescription` reads it as the ZMX import does, power
  in y; a toroid curved in both sections or with its power in x, no; its EFL is the power
  section's); `file_rectangle_mm` (`SQAP`, inside all faces); (`needs_own_stop` False: a
  design with no stop of its own, the coma corrector); `paraxial_focal_length_mm`. In `c` as it
  needs the prescription reader and glass data. A model glass on `SURF 0` is the object's
  medium, allowed; the focal length check starts in it (`c.immersion.object_medium`, #318); one
  it cannot hold is a reason, not a crash. A model glass in the lens is held by its numbers
  (`c.prescription.model_glasses_in_zmx_text`, #144); one that is no glass is a reason.
- `c.lens_shapes` (#593): `lens_shape_table()` (cached, 1 to 6 s, no file): every optical shape once
  (`LensShape`: surfaces, clear and outer diameter, `parts`), for the search engines (light collection, tube and
  scan lenses). `LensShapeTable.choose(wavelengths_nm, kinds=, vendors=, focal_length_ranges_mm=, ...)` ->
  `LensChoice`: the best part of each shape by coating, its transmission, marks where a coating's range or a
  glass's absorption is unknown, and every shape left out by reason. A glass outside its dispersion formula's
  range is refused (silicon in the visible), and so is a part no longer sold unless `allow_discontinued`.
- `c.lens_shape_arrays`: `surface_arrays` (padded numpy arrays of many lenses, either way round) and `lens_faces`
  (each face's `face_reflection.Face` with a part's coating). No tracing.
- A design made of catalogue lenses, searched for (#593 recipe E, the tube lens; scan lenses next). Bench / MCP side:
  scripting.md; the search window: `c.strehl_adapter` and the adapters (`c.scan_lens_adapter`, `c.expander_adapter`), bench.md.
  - `c.oriented_lenses`: `lenses_for_search(table, wavelengths, wanted, least_clear_radius_mm, any_coating,
    preferred_vendor)` -> `SearchLenses` (`oriented`, `parts` to buy, `left_out` counts by reason; `narrowest(most)`).
    Round spherical lenses of 2 to `MAX_SURFACES` surfaces only. `OrientedLenses`: each shape both ways round as arrays
    from `lens_shape_arrays.surface_arrays`, in 4 slots, with paraxial `matrices`. `clear_radius_mm`: the maker's
    stated clear aperture, else `CLEAR_SHARE_WHERE_NOT_STATED` of the radius. Not `LensShapeTable.choose`: that has no
    "any coating", no parts refused by name and no stated clear aperture.
  - `c.fast_trace`: numpy only. `Light`; `trace(lenses, combination [n, k], gaps [n, k - 1], pupil distance, light)`
    -> `Traced` (RMS wavefront in waves per field and wavelength at one flat plane, tilt and common focus fitted out;
    `rim_use` > 1: light at a rim); `third_order` -> `Sums` (Seidel sums over the real surfaces at the real gaps, each
    wavelength, and `spherical_sizes_waves`); `last_gap_for_focal_length`. A ranking tool, never a result.
  - `c.search_pupil` (#632): how the searched light lies across the pupil. `Light.semi_diameter_mm` is half the LIT width
    (`lit_width_mm`: a Gaussian beam goes out to the scanner's face, the back aperture or next mirror, else 1.5 x its 1/e^2 width),
    `Light.fill_factor` the 1/e^2 width over it (None: even), `Light.beam_mm` the beam's own width. `search_pupil(fill)`: the rays,
    weights and shape covariances for `fast_trace`, `mounting_loss`, `relay_combinations`; `radial_rule` for the expander's fan.
    Requests have `beam_profile` and `lit_diameter_mm`; `searched_design.set_light` puts both on the bench, `found_on_bench`
    turns them back to the 1/e^2 width in front of a scanner. Report `beam_mm`, compute with the lit width.
    The forms and the line of what is asked give fill and power too (`search_forms.fill_words`, by `scanner_parts.part_beam_fill`, the bench's own
    `beam_fill` of the part alone, so that both agree, #635): of the whole face, not the clear aperture.
    `searched_design.shares_through`: light lost is counted by power for a Gaussian beam. Test `test_search_pupil`.
  - `c.lens_search`: `search(SearchTask, lens_count 1..3, progress, stop)` -> (`Found` best first, `Coverage`). All
    pairs traced; all triples (first gap at `FIRST_GAP_SHARES`, last from the focal length) summed, the best
    `TRACED_TRIPLES` traced; first gap of the best `REFINED` moved with real rays (`refine`). The focal length is held
    at the value asked for wherever a gap gives it (`SearchTask.complete`, `reach`, `has_focal_length`); the tolerance
    is only for the rest. `SearchTask.pupil_distances`
    and `.penalty` are the hooks for a recipe with more targets (scan lens: telecentricity, mirror distance).
  - `c.searched_design`: a found combination as an OS (`build_design`, `build_bought_lens`), `refocus` (one flat
    plane, RaCr's wavefronts), `measure` -> `DesignMeasures` (RaCr's own analyses), `as_built` -> `AsBuilt` (the
    tolerance analysis's own builds, default set, from `c.quick_builds`; `median_error`; `stop` raises `Stopped`;
    `is_behind` ends it after `FEWEST_BUILDS`). `compute_psf(with_picture=False)` for the numbers alone.
  - `c.quick_builds` `simulated_builds`, `strehl_of_build`: the draws of the tolerance analysis, each build traced with few
    rays (`build_model`'s quadrature) where a few lights put the plane: 0.1 s a build with 13 fields and 5 wavelengths, where
    `tolerancing.evaluate_build` takes 5 s; medians within 0.005. Light cut by a rim gets `MANY_RAYS`; a wavefront over `SCATTERED_WAVES` (0.17 RMS) too, and a scan for its peak: with few rays
    such images came out as 0 to 0.7 for 0.05. A gap is picked as `_pick_gap` does. Do not go back to
    `run_tolerance_analysis` in a search: two lenses took 42 minutes. Test `test_quick_builds` compares the two.
  - `c.tube_lens_request`: `TubeLensRequest`, `checked` (defaults as shares of the focal length, refusals).
  - `c.tube_lens_result`: `FoundDesign` (parts, gaps, `measures`, `score`, `save_project`), `TubeLensResult`
    (`designs`, `single_achromat`, `bought_lens`, `covered` sentences, `coverage`, `to_plain`, `save_projects`), and
    the sentences (`coverage_sentence`, `left_out_sentence`, `nothing_found`, `tie_sentence`,
    `tolerance_sentence`). `give_ranks`: designs too close to call (`are_tied`) share a rank.
  - `c.tube_lens_distance`: where the first lens stands if the search may choose (`TubeLensRequest.farthest_pupil_distance_mm`;
    the window only, not yet in scripts or MCP). `best_distance` tries 4 distances with one and two lenses and the search is
    done at the best; `good_range_mm` (`FoundDesign.good_pupil_range_mm`) halves towards each end with the worst Strehl
    ratio in the best plane, 0.05 less being "about as good". Tests `test_tube_lens_distance`. One lens
    may be far better elsewhere (0.22 at 87 mm, 0.05 at a pair's 20 mm), so the summary names the distance.
  - `c.tube_lens_search`: `find_tube_lenses(request, catalog, progress, stop)` -> `TubeLensResult`. `are_alike`
    (glass, any order), `_promise` / `_promise_measured` (which designs get the costly as-built analysis; see
    `SPHERICAL_SIZE_WEIGHT`), `as_built_wavelengths`, `_first_with_each_count` (the best pair and triple are always
    listed), `_designs_to_build`, `_is_behind`, `_apply_preference`.
- The scan lens from catalogue lenses (#593, recipe C) shares the above (`tube_lens_search`'s helpers, the job code) and adds:
  - `c.scan_lens_task`: `ScanTask(SearchTask)`: the mirror at the front focal point within limits, `even_focus` (one
    plane, worst point best), `even_merit`, costs for the angle at the image, the scan law and a missed focal length;
    `polish` moves gaps and mirror.
  - `c.scan_lens_combinations`: `representatives` (one lens for each kind), `few_representatives` (no more than `MOST_KINDS`, for
    triples: their time goes with the cube, and the swaps mend what a coarse choice misses), `all_triples` (first-order filter
    as a table, third-order sums, best 20,000 traced), `improved_by_swaps` (each lens for every other). Lists are judged with `focal_length_waves=0`.
  - `c.scan_lens_growth` `larger_designs`: four and five lenses, from the best with one fewer (every kind of lens in every
    place) and from two beginnings drawn at random (a diverging lens first; two equal achromats last), each way gone on with
    apart, as the grown ones crowd out beginnings that lead further; `varied` keeps the
    best of each order of converging and diverging lenses, then exchanges as with three. `_searched_each_place(smaller=)`.
  - `c.mounting_loss` `mounting_loss_waves`: what decentred and tilted lenses add at full field, to third order (from
    paraxial rays, for millions of combinations); part of the merit (`ScanTask.mounting_loss_weight`), so the search is
    for quality as built.
  - `c.scan_lens_measures`: `refocus_evenly`, `measure_as_asked`, `scan_measures` -> `ScanMeasures` (RaCr's own analyses).
  - WAVELENGTHS ONE AT A TIME (#636), `ScanLensRequest.one_at_a_time`, as in the relay search (below): the combinations are searched twice
    (own focus, one focus), the shortlists taken in turn (`c.search_finish` `in_turn`, `strehl_together`, `TOGETHER_BUILT/LISTED`: shared with
    the relay), `put_scan_lens_on_bench` opens the middle wavelength in its own focus. The form has no "together" box; an older saved search may.
    Tests: unit `test_scan_lens_uses`.
  - `c.scan_lens_request` `ScanLensRequest`, `checked_scan`, `mirror_sentence` (does the beam fit the mirror), `room_sentence`;
    `c.scan_lens_result` `ScanDesign` (`made_for`), `ScanLensResult` (`achromat_pair`, `others_to_buy`), `scan_bought_sentence`; `c.scan_lens_search` `find_scan_lenses`.
  - Tests: unit `test_scan_lens_request` `test_scan_lens_search` `test_scan_lens_growth` `test_scan_lens_jobs` `test_mounting_loss`, table `tests/small_scan_lens_table.py`.
- `c.tube_lens_result` `comparison`: the first design against another in words, for all three searches; with
  `unknown_loss` for a bought lens (`bought_sentence`), whose own making errors nobody knows. Limits do not hold for what
  is only compared: `compared_notes` says so, in the notes and in the sentence.
- `c.search_limits` (#593): two limits every request has, by inheriting `SearchLimits` (`free_space_mm` / `free_space_at`;
  `largest_gdd_fs2`, or `pulse_fs` + `longest_pulse_fs`, at `pulse_wavelength_nm`). A new recipe: inherit it, call
  `checked_limits` and `fewest_with_space` in its `checked`, `lenses_within_limits` on its `SearchLenses`, give its task
  `limits=task_limits(...)` (`SearchTask.smallest_gap` and `.allowed` hold them), list `space_and_pulse(state, request)`,
  drop with `why_over_limits`, and say `limit_sentences` and, with no design, `nothing_found_sentences(...,
  limits_in_the_way(...))`. Free length = glass to glass along the axis, rims included (`free_lengths`). "between" with three
  lenses = one search per gap (`each_place`). GDD: `c.dispersion`; unknown glass is None, and over any limit. Test `test_search_limits`.
  Swapping a lens has the same options with places of its own: `c.lens_swap_limits` (bench.md).
- `c.assembly_errors` (#611): an assembly off as one body in the tolerance analysis (`ToleranceSet.assemblies_as_one`, off by default): `bodies` by
  a key below 0 (`body_index`), `spread` (called by `perturbed`) gives its decentre and tilt to its lenses; those are then held to `CUSTOM_MACHINED` in `lens_tolerances`.
  A sealed part (`c.sealed_parts`, bench.md, #639) is a body whatever that setting, also on a return pass (`sealed_bodies`), and its elements have no errors
  of their own (`SEALED_BASIS`); set for any of them, decentre and tilt are the whole part's, what is inside is refused.
- `c.lens_swap_builds` (#626): `builds_of_designs` of the lenses a swap lists (`LensSwapRequest.builds`, 40; the bench's own tolerances); near the
  diffraction limit (`NEAR_THE_LIMIT`) `_LensSwap._by_builds` puts them in order by the middle one (`LensAlternative.builds`, `LensSwapResult.is_by_builds`).
- ANY COATING (#593) allows two to three times the lenses, so pairs are ranked by their sums and `lens_search.TRACED_PAIRS` traced
  (how deep the good ones stand: beside that number), and triples are formed among few kinds. `FoundDesign.all_coated`;
  `with_coated` has the best coated designs judged too, for `search_finish.other_coatings_sentence` (`TubeLensResult.other_coatings`).
- What to make adjustable, and quality against number of lenses (#593), for all searches (`c.search_finish`:
  `advise_designs` after the ranking, `compare_lens_counts`; a new recipe calls both):
  - WHAT THE RANKING ASSUMES IS ADJUSTED. Tube and scan lens (`searched_design.as_built`): in every build the image plane
    is refocused AND, where the tolerance analysis finds that one gap helps, that gap is set (+-2 mm; which:
    `AsBuilt.adjusted_gap`, from 1). Nothing is centred, the mirror or pupil distance is not set. Expander: only the
    gap that makes the light parallel. `adjustments` starts lower for an image: from the image plane alone.
  - `c.build_model` `BuildModel`: a build's wavefront as the design's plus, for each error, a part that goes with it and a
    part that goes with its square, from RaCr's own wavefronts at +- each error (`imaging_model`, `expander_model`). Some
    300 builds in 15 ms, so each choice is tried on the SAME draws. Products of two errors are left out.
  - `c.adjustments` `imaging_advice` / `expander_advice` -> `AdjustmentAdvice` (`needed`, `tried`, `fixed_gaps`, `focus_*`,
    `advice` in words): the focus alone, then the best gap (+-2 mm) or centring (x and y, +-1 mm), then a second; one that
    gains < `WORTH_STREHL` is left out; a gap goes before a centring within `GAP_PREFERENCE`. Travel and fineness: the least
    and the coarsest that cost <= `SLACK_STREHL`. The first `CHECKED_BUILDS` builds are traced (`quick_builds`); the difference is
    in `gain_error`. Off by more than `MODEL_OFF_STREHL` (very poor designs): `TRACED_IF_OFF` builds are traced instead.
  - `c.lens_counts` `quality_by_lens_count` -> `LensCountQuality` rows, `lens_count_advice`: from designs already judged,
    listed or not. A lens must add `WORTH_A_LENS` and more than the builds' uncertainty; a change within
    `SEARCHES_DIFFER` (what two searches of one question differ by) is "about the same". `CountRule`: by which figure (Strehl
    ratio by default; points of light on a detector: `collection_results.LIGHT_RULE`). `most_possible`: says to allow one
    more if the largest number allowed was worth it.
  - In the search window (`c.strehl_adapter`): the list from `needed`, "not sure" unless `is_sure`, then the focus and the
    plain spacers in its own words (`advice` would say the list twice); lens counts by `position` in `designs` (0: the one
    beside them of that `name`, or none), under `lens_count_advice`; `adjusted_gap` in the design's notes.
  - `c.search_finish` too: `step_shares` (`StepShares`: how each engine divides its progress bar), `BestSoFar` (`on_better`),
    `judge_in_turn` (the builds of the designs, then of those beside them: scan lens and relay search; #627: the others still have a loop of their own).
  - Tests: unit `test_adjustments` (known answers, against `Bench.what_if`) `test_lens_counts` `test_search_finish`.
- Scan lens and tube lens together from catalogue lenses (#593): mirror, scan lens, tube lens, back aperture; parallel in, parallel out.
  - `c.relay_task`: `RelayTask`, `Relays`. `complete` sets in closed form one gap in the scan lens (its focal length, free in a
    range), one in the tube lens (`magnification` times that), the gap between (parallel light), and where the mirror is imaged
    from where it stands. `trace_at`: real rays against parallel light at the back aperture, ONE curvature for all angles and
    colours, and how far the beam wanders, as a share of the BACK APERTURE (not of the beam). `polish` moves what is free. Magnification >= 1.
  - `c.relay_combinations`: wavefront errors ADD: `judged` traces each scan lens and each tube lens (from the objective's side, the
    beam turned over by the image) once, `joined_groups` compares all pairs of two lists by a matrix product on `NUMBERS_KEPT`
    numbers, `improved_by_swaps`, `with_one_more`.
  - `c.relay_lists`: `searched_relays` (lists at each of `focal_grid`, `MIRROR_SHIFTS`, then polish, swaps, a third tube lens
    grown), `found_apart` (the best scan lens and the best tube lens chosen alone, put together).
  - WAVELENGTHS ONE AT A TIME (#636), `RelayRequest.one_at_a_time` (more than one, not `colours_together`): `Light.own_focus` sets the focus for each in the fast
    trace; `judge_in_focus` does so for `DesignMeasures.strehl` (`strehl_in_one_focus`: as before). `c.wavelength_uses`: `judged_wavelengths` (a range of three -> its ends and the
    multiples of 40 nm), `uses_of` (each alone, every two, all). Each build is scored for all uses from the same rays: `BuildModel.strehl_in_groups`, `Builds.in_use`, `AsBuilt.in_one_focus`.
    `searched_relays(each_focused=True)` makes the lists once and refines them for both kinds; `TOGETHER_BUILT` / `TOGETHER_LISTED` relays best in one focus are built / listed too. The bench
    opened has the middle wavelength and its focus; the fixed beams beside it all of them in one. `c.report_in_use` `report_in_use(report, use)`: the report ranked anew for a use, no search (`ReportedDesign.uses`, `use_warning`). Test `test_wavelength_uses`.
  - `c.relay_symmetric` (#608): `mirror_pairs`, at magnification 1 only (`SAME_MAGNIFICATION`), for 2 + 2 and 3 + 3: the scan lens lists
    with their own mirror image as tube lens, lenses exchanged two at a time, gaps tied (`polish(mirrored=True)`);
    `is_mirror_pair` (same part numbers, gaps within `SAME_GAP_MM`; the two mirrors' distances may differ a little). `SearchedRelays.symmetric`.
    `c.relay_search` ranks the best with the designs (`_with_symmetric`: one row more than asked for; none if the list has the same relay,
    `_same_relay`, or a symmetric one as good), judged last of them by the same builds: the others keep figures and order. `RelayDesign.is_mirror_pair`,
    `symmetric_words` (its mark), `RelayResult.symmetric` (that design), `symmetry`. If it is first, `compare_lens_counts(first=)` names it.
  - `c.relay_plossl` (#608): `best_plossls`: two Plössl pairs, each one achromat twice as `plossl.face_as_plossl` puts them; all scan
    x tube pairs of about the ratio (`RATIO_REACH`, `FOCAL_REACH`: first that gives any), only the mirror moved (`RelayTask.settled`). `RelayResult.plossls`.
  - `c.relay_to_buy`: `_pairs_to_buy` (scan lens + tube lens) and at magnification 1 `scan_lenses_twice` (the second `reversed`; both
    mirrors at HALF THE SUM of the two distances, not at the maker's): `RelayResult.scan_lens_twice`, `other_scan_lenses_twice`,
    `bought_twice` (`beats_the_best`: capitals and first in the summary if it wins), `caveats_of_twice`.
  - `c.relay_measures`: `build_relay`: source plane = middle of the mirror; an IDEAL LENS (no errors, f / 10; as wide as a beam that overfills the aperture) at the back aperture, marked
    as such, stands for the objective. Refocusing behind it = moving scan lens and tube lens apart (`spacing_per_focus`).
    `measure_relay` -> `DesignMeasures` + `RelayMeasures`.
  - `c.found_on_bench` `put_on_bench` (relay AND scan lens search, at their end): `FoundDesign.on_bench`, two `NamedDesign`s: first
    `with_scanner` (one wavelength, 5 angles, uniform beam as judged; no scanner named: `plain_mirror_mm`), then the fixed beams. The
    project file, `open_found_design`, the window's button and Compare take the first; `FoundDesign.state` stays what was judged (slow
    lens): curves and measures use that. Relay: `with_real_objective` = `c.sine_lens` of `objective_for` (given, else 15 mm, else the shortest
    for NA 0.95), focused again. A thin ideal lens there flatters (0.02 to 0.12 at f = 15 to 10 mm). The bench's tolerance set has every
    colour, and the scan-to-tube gap as compensator. Window: `SearchResult.on_bench` -> `WorkerSearch.versions` -> `OpticalModel.open_versions`.
  - Onto a NEXT SCAN MIRROR in place of an objective (in the window an entry of its own, bench.md): `RelayRequest.next_mirror` (None, `PLAIN` or a scanner's part number;
    `back_aperture_mm` is then the beam's width on it, `NEXT_MIRROR_SPACE_MM` the room). The search is the same: only the words
    (`arrives_at`), the focal lengths (`SCAN_FOCAL_ONTO_MIRROR_MM`: 1:1 at 4 mm and 13 deg, four lenses give 0.42 as built within
    60 mm and 0.66 within 100 mm, five 0.76, six 0.82; 5 mm wide on the next mirror 0.73, 0.83, 0.84, so there five do) and the bench differ: `put_between_mirrors`: the next scanner at rest, across the first and set to scan as far as the first one's scan arrives there (#652; its part's limit if less); parallel light leaves the next mirror, and `with_lens_behind` puts an ideal lens f = 50 mm one focal length behind it, image plane in its focus, only to see the image (#610). So the space between
    scan and tube lens (about 1 mm) sets the search's one focus for the whole scan (`parallel_on_the_whole`); the bench does not tolerance parallel light; the scanner stands still (`angle_count=1`), for a
    catalogue scanner cannot be told not to scan and owns the fields.
  - `c.relay_request` `RelayRequest`, `checked_relay`; `c.relay_result` `RelayDesign`, `RelayResult` (`apart`, `gain`, `others_to_buy`); `c.relay_to_buy`: the pairs to buy, set up for the light;
    `c.relay_search` `find_scan_relays`: which relays are built in full comes from `_expected_error` (`c.build_model`);
    `on_better` first while the lists are made (`_EarlyBest`).
  - `adjustments.relay_advice`; `lens_counts` takes the numbers of lenses to compare (`counts`).
  - Tests: unit `test_relay_search` `test_relay_symmetric` `test_relay_bought_twice` `test_scan_relay_jobs` `test_found_on_bench`, table `tests/small_relay_table.py`.
- The beam expander from catalogue lenses (#593): parallel in, parallel out, so no focal length, image or field.
  - `c.expander_task`: `ExpanderTask`: `solved` (the gaps in closed form: two lenses, parallel light; three, the exact ratio
    too), `allowed`, `sums` (third order + colour, foci counted), `trace` (one fan, RMS wavefront against a plane wave).
  - `c.expander_combinations`: `all_pairs`, `all_triples` (table per first lens, then swaps among all).
  - `c.expander_measures`: `measure_expander` (RaCr's analyses; `set_spacing` moves a gap until `PupilWave.focus_parabola`
    says the light is parallel; `adjusted_gap`), `expander_as_built` (own Monte Carlo with `error_terms`, spacing reset per
    build: `c.tolerancing` needs an image). Strehl = `against_plane_wave` + `strehl(over_quadrature=True)`, as `compute_psf` of parallel light (#596).
  - `c.expander_request` `ExpanderRequest`, `checked_expander`; `c.expander_result` `ExpanderDesign` (`expander`,
    `expander_sentence`), `BeamExpanderResult` (`simple_pair`); `c.expander_search` `find_beam_expanders`.
  - Tests: unit `test_beam_expander_search` `test_beam_expander_jobs`, table `tests/small_expander_table.py`.
- `c.lens_file_reader`: `read_lens_surfaces`, a lens file's surfaces without Optiland (0.5 ms, not 15 to 25), equal
  to `prescription_from_zmx_text` for all 10,614 files; after new lens files, compare them all again.
- `c.diode_windows` (#144, Rob 261223): a collimating asphere's vendor file (Thorlabs, Edmund; 345 parts:
  A, C, N, 354xxx, Edmund moulded and 681xx) holds the laser diode's window (thin flat plate,
  <= `MAX_WINDOW_THICKNESS_MM`, BK7/N-BK7/K3/ZnSe, in air at either end), for which the lens is
  corrected (without it a fast one is ~4x Airy). `diode_window(entry)` -> `DiodeWindow` (lens
  surfaces, `WindowSpec` uncoated, gap, side). `placement.make_catalogue_elements` places lens +
  window (a `c.windows` window, never narrower than the lens) as an asm named after the part;
  `placement.make_lens` is the lens alone (replacement, previews). OM `add_lens`/`insert_lens`
  (-> `placement.place_run`) and `make_catalogue_part` (-> elements, asm name; the drawer's ghost)
  place both; MCP `add_lens`/`insert_lens` give the lens's index. ZMX import: `match_catalogue`
  compares the lens alone, `join_imported_windows` makes the plate beside it the window, and
  `zmx_import` the asm. `windows.check_spec` also allows a diode window's glass (`WINDOW_GLASSES`: BK7, K3, ZnSe). A symmetric lens (N414) may be matched unturned: its window is looked for on both sides. A vendor's own file whose apertures differ from the catalogue's (63 parts, e.g. 354340) is still not matched (`_same_apertures`).
  Not "Other" (a design's cover glass is its own). Old projects keep their saved surfaces.
- `c.user_parts`: single lenses, or asms (may hold apertures; all listed under "lenses"), saved by
  the user as JSON (`raycrafter-part`) in the platform data folder (`default_parts_folder`);
  `part_from_bench` (a lens alone may record vendor and part number, never a catalogue lens's:
  lookups by them would give it that lens's coating and f); save/load, `rename_part` (a designed
  singlet's number and a designed mirror's label follow the name; never to a catalogue number),
  `delete_part`; inserted like a catalogue lens, two or more elements as an asm. A part keeps
  each element's stop and back-aperture marks (part format 13, #308); insertion hands them on
  only to a bench without one (`c.placement.insert_elements`). GUI: `g.user_part_dialog`.
  A part saved from a live instrument (#398, Rob 261216) keeps its recipe (`UserPart.instrument`,
  the optional part key in `ADDED_PART_KEYS`): reading it rebuilds the elements from the recipe
  (names and marks kept), placing it goes through `c.instruments.insert_instrument` (live again,
  as from the menu). A recipe this version cannot build refuses the part (`load_parts` problems;
  OM `user_parts_and_problems`, read once per choice of a custom part tool (`CustomPartActions.read_parts`);
  the hint then a count and the first reason in the status bar; MCP `list_user_parts` `unreadable`).
- `c.singlet_design` (#368): a real glass singlet from f (+/-), diameter, glass, wavelength and
  shape (`SHAPES`: plano, equi, best form, meniscus by Coddington q), for an object at infinity;
  centre thickness from a minimum-thickness rule (`default_min_thickness_mm`) or given; optional
  conic or even-asphere front face solved by least squares on its own meridional trace for no
  on-axis spherical aberration. `SingletSpec` -> `design_singlet` -> `SingletDesign` (`lens`: a
  plain `PlacedLens`, so no OS change); `save_singlet_part` saves it as a user part (OM
  `make_singlet_part`). `cylinder` makes the faces cylinders (power in its own y, #365) and
  `width_mm` a rectangle (`rectangle_mm`); curved mirrors: `c.mirror_design`.
  GUI: `g.singlet_form` (in the custom parts drawer, Custom button > Add custom lens). Bench/MCP: `make_singlet_part`.
- `c.oap_parts` (#481, #534): `make_catalogue_mirror(entry, z, **settings)`, a catalogue mirror (OAP, or
  curved and on axis) as a `PlacedMirror` tagged with `OapPart(vendor, part_number)` (the names, and the file's key
  `oap_part`, are from when only OAPs had a part); `part_of`. An on-axis part's shape and size are fixed too. An OAP on the bench is only a catalogue part
  or one read from a file or an old project (Rob 261221: real systems; hand-made OAPs removed): its
  geometry is fixed, `fold_mirrors.set_mirror` refuses to change its radius, conic, angle, shape,
  size or offset, or to make another mirror one (`_refuse_shape_change`); only its turn,
  `collimates`, label and place change. `make_mirror` / `off_axis_settings` stay as internal builders
  (the catalogue, tests).
- `c.mirror_design` (#368): a curved mirror from f (+ concave, - convex; an OAP's RFL) and
  diameter, face in `FACES` (sphere, paraboloid, other conic; no off-axis parabola, #481): `MirrorSpec` ->
  `design_mirror` -> a plain `PlacedMirror` (`c.fold_mirrors.make_mirror`'s rules), labelled with
  `mirror_name`; `save_mirror_part` saves it as a user part (OM `make_mirror_part`), the label
  the part's name. GUI: `g.mirror_form` (Custom button > Add custom mirror). Bench/MCP:
  `make_mirror_part`.
- `l.off_axis_parabolas` (#481): catalogue off-axis parabolas (Thorlabs MPD, Edmund), 90 degree parts
  only, as `CatalogEntry` with `off_axis` (`OffAxisData`: parent f, angle, sources) set, `zmx_text`
  empty, `focal_length` = RFL, category `OFF_AXIS_PARABOLAS` (grouped by diameter like lenses),
  `coating` a name only (mirrors reflect perfectly; `suits_wavelengths` is always true for them).
  `load_off_axis_parabolas()`, `find`; `l.vendors.load_catalog` lists them after the lenses, so the
  drawer, `search_catalog` and `search_lenses` find them (`is_mirror`; `LensFilter.lenses_only`
  leaves them out when choosing a lens to replace). Placing is `c.oap_parts.make_catalogue_mirror`
  (the Mirror tool's mirror from the same numbers, tagged `PlacedMirror.oap_part`; only `turn_deg`,
  `label`, `collimates` may go with it); `OM.make_catalogue_part` is what the drawer places (a lens
  or a mirror), `OM.make_mirror/add_mirror(part_number, vendor)` what Bench and MCP call; `make_lens`
  / `add_lens` refuse an OAP's number. Not in the files: thickness (a `PlacedMirror` has none).
  Source: the vendors' ZMX files (not shipped), read by `scripts/make_oap_catalogue.py FOLDER` (own
  small reader of CURV, CLAP, OBDC: `zmx_import` refuses EO 36599, whose break is 0.1 mm off; checks
  the vendor's stated size and stops if it differs). Edmund's stated size ("25.4 X 50.8") is the
  parent f: the file's decentre (the RFL) is twice it. EO 36591 has only a ZDA: entered by hand.
  132 more of Edmund's (#534) come from `edmund_mirrors.json.gz` (next entry); no part is in both files.
- `l.mirrors` (#534): Edmund's curved mirrors used on axis, 339: concave spherical 187, parabolic 80, convex 72.
  `CatalogEntry` with `on_axis` (`OnAxisMirrorData`: radius + concave, conic, sources) set, `zmx_text` empty, category
  `MIRRORS`, `family` Edmund's; one entry per coating variant, `coating` a name from the vendor's description
  ("Not stated" where it says none). `load_mirrors()`; `find_mirror` (these and the OAPs: what project files
  look up). `mechanical_diameter_mm` is only listed; the mirror placed has the clear diameter.
  `scripts/make_mirror_catalogue.py FOLDER` (the folder of full catalogues) writes both lists of the file
  from the prescriptions, never the descriptions' sizes or an OAP file's image plane; stops if f is not the stated
  one, keeps a part `make_oap_catalogue.py` has and prints where the two differ (none is in both now). Left out:
  mirrors with a hole (`CLAP` with an inner radius: all 14 elliptical, 4 parabolic), OAPs not at 90 deg (130).
  Not recognised on import: Edmund's own files of convex mirrors (their image is at the virtual focus, behind the
  mirror) and of the OAPs with a decentred break are refused by `c.zmx_unfold`; RaCr's own exports come back.
- `l.scanners` (#451): `load_scanners()` -> `ScannerEntry` (maker, part, `kind` galvo|resonant,
  `mirrors` in beam order, `pivot_spacing_mm` / `face_spacing_mm` of a pair, `max_beam_diameter_mm` (the maker's rated beam, information only: the bench uses `c.scanner_parts.passing_beam_mm`; None for CRS; `beam_rating` keeps `value_mm`, `status`, `text`), `datasheet_angle`,
  `sources` (vendor-folder file names only; no web links, Rob 261221: they go stale), `notes`); `ScannerMirror` (`outline`: `MirrorOutline` polygon in the face's u/v axes
  tied to the shaft, or a free ellipse; thickness, pivot depth, `max_optical_angle_deg` to each side,
  `turn_deg`, `travel_sign`: +1/-1, which way along the catalogue's v the light runs over the face, measured for a pair (-1 first, +1 second), -1 for a single, needed by `c.scanner_parts` to write the outline in a bench mirror's axes, `clear_aperture_mm`: what the maker states as clear, along and across the shaft; CRS only, information); `optical_angle_each_side_deg` (mechanical x 2, peak-to-peak / 2).
  No Qt, no OCP. Source data: `scripts/data/scanners.json` (datasheet fields by hand; mirrors
  written by `scripts/measure_scanners.py`, which reads the vendors' STEP files from a folder
  given on the command line, needs OCP, finds each shaft as the line with the most cylindrical
  face area and the plate beside it, and prints what it could not find); packaged by
  `make_catalogs.py --scanners`. Not shipped: STEP files, housings.
- `l.polarisation_parts` (#592): Thorlabs' polarising and non-polarising cubes (bare, 16 and 30 mm cage; `CubeData.is_split`: shares p and s alike), variable beam splitters, Glan-Laser and Glan-Taylor polarisers and mounted wave plates.
  Not in `LensCatalog`. `load_polarisation_parts()`, `find_polarisation_part` (takes the "/M" number too: one entry for both), `search_polarisation_parts(text, wavelengths_nm, kind)`; `PolarisationPart` with `PlateData` and / or `CubeData`.
  Made by `scripts/make_polarisation_catalogue.py` from the saved text of the product pages (not shipped; the pages' robots.txt asks for 30 s between them). Its docstring says how limits, extinction ratios and thicknesses are used:
  a multi-order plate's waves are the whole number (+ 1/4, 1/2, 3/4) nearest what its thickness of quartz gives, and the script stops if none is near. Left out: the dual-wavelength plates (their order is not stated), unmounted plates, the high-transmission high-ER polarisers (Rob).
- `scripts/make_catalogs.py`: builds each vendor's packaged file from its full catalogue (JSON),
  keeping what `unsupported_reason` accepts; a singlet or doublet with `SQAP` gets `rectangle_mm`
  and its height as its clear diameter. `--vendor` remakes only the named ones. A tuple
  `BUILD_INPUT_PATH` names several full catalogues, merged (`merged_catalogs`; `l.other`). A
  vendor module with `package` (`l.whitebox`) is given its `BUILD_INPUT_PATH` folder instead.
  Optional vendor hooks: `packaged_record` (the record shipped in place of the full catalogue's)
  and `needs_own_stop` (`l.other`, for the coma corrector).

## Provenance (2p_tissue_phantom#1, #9)
`CatalogEntry.provenance` says how far a design can be trusted; the keys and meanings are
`PROVENANCE_MEANINGS` (an unknown one raises). Set today: the patent objectives and eyepieces of `l.other`, its generic eyepieces (`generic`), its
coma corrector (`published-design`)
(`patent-pre-2010`: filed before 2010-01-01; lens-vault works the tag out from the patent's
filing date, `patent_filed`, both in the record's `patent_objective`) and every black box of
`l.whitebox` (`black-box`). Left empty: lens-designs.com designs, Thorlabs and Edmund lens files
(no tier). `datasheet-only`, `patent-post-2010`, `full-prescription` and `measured` are not set
by anything yet (no part has them). Shown read-only in the lens browser's tooltip
(`provenance_line`) and in `search_lenses` results. Not in project files or user parts (a placed
lens keeps no catalogue provenance; a new key there would go in the file format's added-keys table,
files.md Rules).

## How to add a vendor
1. `l/<vendor>.py` with `VENDOR_NAME`, `VENDOR_CODE`, `CATALOG_FILE_NAME`, `BUILD_INPUT_PATH`,
   `PER_SURFACE_APERTURES`, `exclusion_reason`, `load_lenses` (map families to categories, coatings to names, ranges
   and reflectances).
2. Add it to `l.vendors.VENDORS`; run `scripts/make_catalogs.py`.
3. Update #144 with what it leaves out.

## How to add an off-axis parabola
Put the vendor's `.zmx` (and `.step`, named as a source only) in the OAPs folder, add a rule to
`scripts/make_oap_catalogue.py` if the vendor is new (what states the size and coating), run
`uv run python scripts/make_oap_catalogue.py path/to/OAPs`, and add the part to `test_oap_catalogue`
if its numbers are not covered by the parametrised checks. A part with no ZMX goes in `HAND_ENTERED`.

## How to add a scanner
1. Add the part to `scripts/data/scanners.json`: maker, part number, `kind`, `sources`,
   `datasheet_angle` (the datasheet's figure, its `convention` from `ANGLE_CONVENTIONS`, `status`
   and the words) and a `measure` block (`step_file`, `mirror_count`, `beam_order`; optional
   `plate_beside_shaft` for the QS45 plates, which lie to one side of their shaft, and
   `convex_hull`, which fills a notch in an outline: the catalogue's outlines must be convex;
   `outlines_from`, mirror index -> single part number, where a pair's CAD simplifies a plate:
   QS20XY's X mirror takes the QS20X-AG's outline, Rob 261220). A
   part with no STEP file, or whose resonant mirror the script cannot find (GRS8-AG: read off the
   CAD by hand), gets its `mirrors` by hand (`outline_ellipse_mm`, thickness, pivot depth,
   `turn_deg`). A scan-head kit whose STEP file is only a housing cannot be measured: LSKGG4/M is
   built by hand from the QG4X-AG and QG4Y-AG mirrors and the guide's 4.33 mm face gap (no CAD
   pose in `CAD_MIRRORS`); LSK-GR08/M is left out (its guide names no galvo mirror). A pair also needs its plates' CAD pose in `CAD_MIRRORS` of
   `tests/test_unit/test_scanner_parts.py`.
2. `uv run python scripts/measure_scanners.py path/to/scanners --part "<part>"`; read what it says
   it could not find, and add to `notes` anything uncertain.
   Give it a `beam_rating` {value_mm (null if none stated), status (how sure: never invent), text}; it is required by `make_catalogs.py --scanners`.
3. `uv run python scripts/make_catalogs.py --scanners`; add the part to the extents in
   `tests/test_unit/test_scanner_catalogue.py`.

## Rules and pitfalls
- Searching for a design (#593): every number shown comes from RaCr's analyses of the built OS (`searched_design`),
  never from `fast_trace`. The one exception is `c.build_model` (built from RaCr's wavefronts, checked by traced
  builds) for what to adjust. Rank by quality as built, not on paper. A new recipe is a `SearchTask` subclass and its
  own request and result modules; do not add recipe rules to `lens_search` or `fast_trace`.
- `lens_search` holds `ROWS_AT_A_TIME` combinations at once: raise it and the search passes 1 GB.
- `l` must import without Qt or the GUI (`from raycrafter.lenscatalog import thorlabs`), and
  must not import `raycrafter.core` at module level: `c` imports `l` as it loads (cycle).
  `l.whitebox` imports `c.black_box` inside its functions.
- Only lenses `c.lens_support` accepts are shipped: a `LensSurface` holds spheres, conics, even
  aspheres and cylinders with their power in y, and would silently drop a toroid curved in both
  sections, say. Missing types are all listed in #144.
- Cylinders (#365, log 261220): Thorlabs' and Edmund's are offered under `CYLINDRICAL_LENSES`,
  Thorlabs' cylindrical achromats (ACY) too, not under Achromats. A catalogue lens is placed at a
  turn of 0 (power in y); `c.replacement.replace_lens` gives a cylindrical or rectangular
  replacement the old lens's turn. An imported ZMX lens is matched to a catalogue cylinder only
  if its faces are cylinders too, and a rectangular one only to an entry of its rectangle (in
  its own x, y); the match takes the file's turn (`c.zmx_import_catalogue`, #476). The file
  holds no coating, so a coated part may come back as its uncoated twin (as round lenses do).
- Edmund records left out by name (`exclusion_reason`): inked twins, relay lenses, the
  categories not mapped ("Other": what lens-vault could not classify) and the
  aspheres whose file has a wrong thickness (`WRONG_THICKNESS_PARTS`). Balls and half-balls are
  `BALL_LENSES`, drum lenses `ROD_LENSES`, eyepieces `EYEPIECES` (log 261213). The focal
  length check cannot find a wrong thickness or asphere term: after adding aspheres, trace
  their spots, on axis and off, with and without the asphere. `l.other` leaves out
  `WRONG_CONIC_PARTS`, found that way, `NOT_YET_REVIEWED_PARTS`: 20 lens-designs.com designs
  that pass only since #216 (#319), `UNDERWATER_PARTS` (an underwater camera lens: object in
  water its record does not state), `IMPLAUSIBLE_MODEL_GLASS_PARTS` (dPgF 0.748, 0.06),
  `MISSING_IMMERSION_PARTS` (an immersion objective whose file ends in air) and
  `UNREADABLE_GLASS_PARTS` (VC78_MOLD's absorption table is out of order, #535).
- An immersion design's object medium (`SURF 0`) is not part of the lens on the bench: the
  user fills the gap on its front; `c.immersion` warns until then (bench.md). A
  design whose file has a medium there that its record does not state (`stated_immersion`)
  stops `make_catalogs.py`. Notes shown to users name no person and no private path.
- Offer every lens that can be traced, but none likely to be odd (log 261201). Thorlabs'
  fused silica lenses arrive from the full catalogue with their glass already named SILICA.
- lens-vault checks a vendor lens's focal length with RaCr's own glasses (`c.glass_catalogues`,
  a dependency pinned in its `uv.lock`): after adding glass data, upgrade it there, rebuild the
  full catalogues, then run `make_catalogs.py` (log 261213).
- A part number may be used by two vendors: look up with the vendor (`LensCatalog.find`/`get`).
- A packaged file's `source` block keeps only vendor, date, OL version and count (tested).
- Edmund: coating values are published limits; sources in the comment above `COATINGS`
  (their site refuses automated reading). The aspheres' `VIS`/`NIR`/`UV` codes are plain
  "BBAR (...)" coatings, 1.5 % per surface, not VIS 0°/NIR I/UV-AR (#162). A wrong code in the
  file is corrected by part number in `CORRECTED_COATING_CODES` (67260: NIR, the file says VIS).
  Corning 7980 lenses trace as SILICA.
  Glass choices are to be checked in Zemax (evaluation#4).
- Two sizes (#145): `CatalogEntry.semi_aperture` / `rectangle_mm` stop light, as in the vendor's lens file;
  `outside_diameter_mm` is the glass where it is larger (Edmund's, 268 molded aspheres and mounted cylinders of
  Thorlabs'), and `c.placement.make_lens` gives a placed lens both. None = one size for both; `description` says why where
  it is not the whole glass (`l.outside_sizes` notes). `l.outside_sizes.outside_diameter` takes the glass from the part's
  name, else the file's MEMA. `FACES_END_BEFORE_RIM`: 13 parts whose faces cannot reach it.
- `stated_clear_mm` (#145): the clear aperture Thorlabs states (`l.thorlabs_apertures`, applied at load: 90% of the
  diameter for most, 80% for ZnSe and Ge, a value per part for aspheres; a lower limit ">" is used as the value;
  discontinued achromats have their family's 90%; none for MAP pairs and AC254-...-E3), where less than passes. It stops no
  light: `c.clear_aperture` warns (analyses.md).
- The bench keeps only glass names, so a lens whose file means another glass by a name
  (Schott `F2`; the file's meaning is its `GCAT` catalogues' glass, not Optiland's reading of
  it) is left out (`unsupported_reason`); a name no catalogue has is refused (#213,
  `c.glass_catalogues`). A glass Optiland lacks keeps its file name in `c.prescription`.
  A model glass (`GLAS ___BLANK`, e.g. Edmund's hybrid layers, most
  lens-designs.com patents) is named by its numbers (`MODEL nd=.. Vd=.. [dPgF=..]`, optics.md)
  exactly as the ZMX import names it, so tracing, project files, ZMX export (Zemax's own
  `___BLANK` line, not a #241 fit), transmission (absorbs nothing, noted) all follow.
- Every design under "Other" has a short name, from lens-vault (tested, #359): a lens-designs.com
  design that newly passes needs a name there before repackaging. An exported design whose file names a
  dated glass catalogue (`OHARA-2018-10-19`) cannot be imported again (#358).
- Design categories have no diameter level in the tree (`group_for_tree` keys them None).
  Coating "Not stated" with an unlimited range, so "Suits the beams" lists them.
- `CatalogEntry.per_surface_apertures` (set by the vendor's `PER_SURFACE_APERTURES`; designs
  only): each surface gets the file's `DIAM` (read from its text, as OL keeps only the stop's),
  `semi_aperture` is the widest. The file's STOP is marked and kept wherever it is, except one
  listed a negative distance in front of the glass (a pupil, not a part); designs left with no
  stop are not offered, except a coma corrector, whose stop is its telescope's mirror. On a bench with no stop a design becomes it, filled (bench.md).
  Designs whose surfaces cross within those sizes are left out. Many `DIAM`s are real sizes,
  others only what the design's own fields need (the browser's tooltip says so, #146).
- Coating variants share prescriptions (hence the heavy compression).
- A lens is listed and filtered by `CatalogEntry.outer_diameter_mm` (the outside size, else the
  mechanical one from the lens file's MEMA lines, added by the build); optics use the clear aperture.
  `search_catalog(min_diameter_mm=)` compares `glass_diameter_mm`: the same, but a rectangle's height.

## Log
In `log/catalog.md`: read it only before changing or reversing a decision; add new entries there.

## Builds of the searches judged by an image (#621, #622)

- `c.build_limits`: `BuildLimits` on every request (`SearchLimits.build_limits`; a dict from `asdict` is taken too).
  Its `mount` goes into `mounting_loss_waves` (`ScanTask.mount`, `RelayTask.mount`), so lenses are chosen for the form's mount too.
  `put_on(OS)` writes them into the design's tolerances, so a later tolerance analysis starts with the same.
  `limits_of(values, source)` reads the form; results saved before the rows existed keep the old limits
  (`BEFORE_ROWS`). A scanner: 1 mm, and `source_moves` (the form's "Scanner can be moved in"; `build_errors` `scanner_moves`) says how it can be
  moved: none, xy (the default) or xyz. Ranking, choice of relays (`relay_search._expected_error`, 15 builds) and advice go by builds with it set so.
- `c.scanner_setting.ScannerSetter` (#625), a `quick_builds.Setter`: in each build x and y until the beam is centred on the back aperture (or next
  mirror), z until the scanned beams stand still there; behind a scan lens alone to its place; 0.1 mm is left. Always made both ways:
  `AsBuilt.each` (ranked), `each_unset`, and `scanner` (`c.scanner_figures.ScannerFigures`: gain, needs_centring, light at the worst angle, travel;
  `setting_steps` words them for card and page). `ReportedDesign.builds_set` is only in searches saved before.
- `c.single_errors.SingleErrors`: one error at a time, judged as the builds (`quick_builds.prepared`,
  `worst_strehls`; an expander by `expander_measures.strehl_of_build`). `curve` follows only the part and
  direction that `costs` found the worst: all of them took minutes for a relay.
- `c.image_scene.ImageScene`: what the page needs of the form. *A better lens* in a beam expander has that of an expander, with the limits of
  the bench it was started with (`BuildLimits.of`); for its other tasks there is none, and the plain page. `aperture_mm` is None for a relay onto a mirror that is not named: only `asked_mm`, the beam's width, is known, and nothing is said to miss it. `ComparedDesign.judged` is the design as the search
  judged it (`Search.judged`, never one of `versions`: with the real objective, 2 % of the tube lens's focal length
  seemed to cost 0.20, not 0.02). NOT the bench: with a scan mirror on the bench, "the source" is the laser before the mirror, and moving
  it says nothing of the scanner's place.
- The Strehl ratio of a relay RISES with the scanner off centre: the ideal lens cuts the beam. The page gives the light
  lost instead (`relay_measures.share_inside`).
- OAP relays (#631) are judged there along the scan only (`along_y`), as their search did: all round, the design itself is worth 0 and no
  error costs anything. `turn` is an error of its own; tilt and turn get a chart (`MIRROR_CURVES`) when a design has OAPs.
- Tests: `test_single_errors`, `test_comparison_imaging`.
