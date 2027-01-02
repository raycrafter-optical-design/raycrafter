# scripting: the Python Bench, the MCP server and the agent link

## Scope
`raycrafter.api` `raycrafter.aberrated_lens_methods` `raycrafter.objective_methods` `raycrafter.instrument_methods` `raycrafter.scanner_methods` `raycrafter.analysis_methods` `raycrafter.aperture_methods` `raycrafter.assembly_methods`
`raycrafter.detector_methods` `raycrafter.phantom_methods` `raycrafter.fold_mirror_methods` `raycrafter.obstruction_methods` `raycrafter.sweep_methods` `raycrafter.collimation_methods` `raycrafter.named_design_methods` `raycrafter.stop_methods` `raycrafter.plane_methods` `raycrafter.field_methods` `raycrafter.gap_methods` `raycrafter.gap_search_methods` `raycrafter.lens_swap_methods` `raycrafter.search_results_methods` `raycrafter.tube_lens_methods` `raycrafter.finite_source_methods` `raycrafter.collection_search_methods` `raycrafter.glass_methods` `raycrafter.wavefront_methods` `raycrafter.polychromatic_methods` `raycrafter.image_methods` `raycrafter.label_methods` `raycrafter.window_methods` `raycrafter.medium_methods` `raycrafter.tolerance_methods` `raycrafter.cylinder_methods` `raycrafter.return_pass_methods` `raycrafter.plate_tilt_methods` `raycrafter.lens_coating_methods` `raycrafter.collar_methods` `raycrafter.material_info`
`raycrafter.design_files` `raycrafter.__init__` `raycrafter.worker_process` `raycrafter.claude_connect` `raycrafter.codex_connect` `ct.*` `m.*` (so `ct.design_download`, `ct.past_searches`: bench.md). Window end of the link: `g.agent_link`
(gui.md).
Tests: unit `test_api` `test_mcp_tools` `test_mcp_server` `test_mcp_unknown_arguments` `test_agent_link` `test_fold_mirror_api` `test_scanner_api` `test_obstruction_api` `test_windows_media_api` `test_tolerance_tools` `test_tolerance_jobs` `test_gap_search_jobs` `test_lens_swap_jobs` `test_tube_lens_jobs` `test_collection_search` (collection.md) `test_tolerance_report_view` `test_search_results_view` `test_summary_evaluation_plane` `test_claude_connect` `test_claude_connect_edit` `test_codex_connect` `test_design_download` (`test_mcp_tools` and `test_api` cover instruments, #377);
integration `test_tool_process`; gui `test_window` (agent edits the open window) and
`test_agent_activity`. `test_api` runs the docstring examples of `Bench`, every `*_methods` mixin,
`design_files` and `l.selection`.

## Map
- `raycrafter.api`: `Bench` (+ `ElementInfo` `FieldInfo` `DesignSummary`). `Bench()` headless;
  `Bench.connect()` drives the open window. Edits go through `DesignTools`; analyses run locally
  on a copy and return NumPy results (`_call`, `_state`). HOT.
- `*_methods.py`, `design_files.py`: `Bench` mixins (`analysis_methods`, `aperture_methods`, `fold_mirror_methods`, assemblies/user parts,
  flds, gaps/SP, detector, stop, planes, sweeps, files incl. `reimport_original_zmx`, tool of the same name), split out to keep `api.py` under 1000 lines.
- `raycrafter.claude_connect`, `raycrafter.codex_connect`: Help > Connect to Claude / Codex (page, config
  status, the `connect-*` terminal edits); Codex reuses the former's helpers.
- `raycrafter.__init__`: lazy `Bench` import so `import raycrafter` doesn't load OL/matplotlib.
- `ct.tools`: `DesignTools`: every agent operation as plain methods on an OM; no MCP library.
- `ct.tool_names`: the tool names by how they run (`READ_ONLY_TOOL_NAMES`, `EDITING_TOOL_NAMES`,
  `TOOL_NAMES`, `BACKGROUND_TOOL_NAMES`, `OWN_WORKER_TOOL_NAMES`, `LINK_ONLY_TOOL_NAMES`).
- `ct.field_tools`: `DesignTools` mixin: `set_field`, `set_finite_object`, `add_field`,
  `remove_fields`, `set_field_wavelengths`, `select_field`, `set_colour_rule`, `set_ignore_field_curvature` (#646),
  `set_rays_per_field`; `field_properties` and `FIELD_PROPERTY_NAMES` (`get_design`'s fields).
- `ct.file_tools`: `DesignTools` mixin: `new_design`, `save_project`, `load_project`, `load_zmx`,
  `reimport_original_zmx`, `save_zmx`, `save_step`.
- `ct.user_part_tools`: `DesignTools` mixin: user parts (save, list, rename, delete, insert) and
  `insert_from_file`.
  HOT.
- `ct.parts_list_tools`: `DesignTools` mixin `get_parts_list`; `raycrafter.parts_list_methods`:
  `Bench.parts_list` (#594; rules in `c.parts_list`, catalog.md).
- `ct.detector_tools`: `DesignTools` mixin: get, set and remove the detector; `list_detectors` (the named ones, `c.detector_parts`).
- `ct.aberrated_lens_tools` (#323): `DesignTools` mixin: `add_aberrated_lens`, `set_lens_aberrations`
  (terms in waves at `wavelength_nm`, default the selected field's; null keeps; `remove`);
  `aberration_properties` gives `get_design` each element's `aberrations` (um, waves, Petzval, S1-S5).
  `fill` (default False for both: only the lens changes) fits the beams to the lens
  (`c.aberrated_lens_fit`, optics.md; "Fill this lens"); the reply has `filled`.
  Bench side: `raycrafter.aberrated_lens_methods` (`ElementInfo.aberrations`: full field and um).
- `ct.return_pass_tools` (#588, return_pass.md): `DesignTools` mixin: `send_light_back`,
  `release_return_pass`; `return_pass_properties` = `get_design`'s `return_passes`, and each element has
  `return_of`. Bench side: `raycrafter.return_pass_methods` (`ReturnPassInfo`, `ElementInfo.return_of`).
- `insert_from_file(file_path, front_z_mm)` (#479, `ct.user_part_tools`): a ZMX or Optiland file's lenses
  into the design (`c.zmx_insert`, files.md). Bench side: `raycrafter.assembly_methods`, returns
  (elements, notes).
- `ct.objective_tools` (#355): `DesignTools` mixin: `add_objective(focal_length_mm, numerical_aperture, immersion_index, working_distance_mm, pupil_diameter_mm, pupil_distance_mm, field_limit, front_z_mm, label, to_sample)` (`to_sample` null: as the window would), `set_objective` (null keeps; `remove_field_limit`, `reset_pupil`). `get_design` elements have `objective` (datasheet values) and `provenance`. Bench side: `raycrafter.objective_methods` (`ElementInfo.is_objective`, `.objective`, `.provenance`).
- `ct.singlet_tools` (#368): `DesignTools` mixin: `make_singlet_part` (designs a glass singlet,
  `c.singlet_design`, saves it as a user part; `wavelength_nm` defaults to the selected field's;
  the reply has `name`, `file`, `design`). Bench side: `raycrafter.assembly_methods`
  `make_singlet_part` (returns the part's name). `cylinder`, `width_mm` make a cylinder or a
  rectangle (#365). `make_tunable_lens_part`: a custom ETL as a user part (`c.tunable_lens`). `make_mirror_part` (#368): a curved mirror (`c.mirror_design`) as a user
  part; reply `name`, `file`, `mirror`; Bench side the same module, returns the name.
- `ct.cylinder_tools` (#365): `DesignTools` mixin: `set_lens_rotation` (0 or 90 deg, #403);
  `cylinder_properties` in `get_design`'s lenses (`is_cylindrical`, `power_angle_deg`,
  `rotation_deg`, `rectangle_mm`); `get_summary`'s `sections` (y and x: focal lengths,
  magnification, f-number). Bench side: `raycrafter.cylinder_methods`
  (`set_lens_rotation`, `section_focal_lengths`).
- `ct.plate_tilt_tools` (#425): `DesignTools` mixin: `set_plate_tilt(element, tilt_deg, axis)`;
  `tilt_properties` in `get_design`'s lenses (`can_tilt`, `tilt_x_deg`, `tilt_y_deg`). Bench side:
  `raycrafter.plate_tilt_methods` (`set_plate_tilt`); `ElementInfo.tilt_x_deg/tilt_y_deg`.
- `ct.lens_coating_tools` (#316): `DesignTools` mixin: `set_lens_coating(element, coating,
  design_wavelength_nm, reflectance_percent, whole_assembly)`; `coating_properties` in `get_design`'s elements
  (`coating`, `can_set_coating`). Bench side: `raycrafter.lens_coating_methods`; `ElementInfo.coating` /
  `can_set_coating`.
- `ct.collar_tools`: `DesignTools` mixin: `set_correction_collar(element, cover_glass_mm | gap_mm | for_bench)`;
  `collar_properties` in `get_design`'s lenses (`correction_collar`). Bench side: `raycrafter.collar_methods`.
- `ct.instrument_tools` (#377): `DesignTools` mixin: `list_instrument_kinds` (read-only), `add_instrument(kind,
  inputs, front_z_mm)` (reply has `instrument`, its id), `set_instrument_inputs(element, inputs)`,
  `detach_instrument`, `remove_instrument`; inputs are a dict by name, as each kind has its own.
  `instrument_properties` gives `get_design` `instruments` (id, kind, name, element_indices, inputs,
  results (null if NaN), warnings: `c.instruments.instrument_results`, so with the clipping check; `verdict`: the panel's sentence, #605).
  A kind with `presets` lists them in `list_instrument_kinds`, each with the `kind` and `inputs` to pass. Bench side: `raycrafter.instrument_methods` (`InstrumentInfo`, `instruments`, `instrument`,
  `instrument_kinds`, `add_instrument(kind, front_z_mm, **inputs)`, `set_instrument_inputs(element,
  **inputs)`, `detach_instrument`, `remove_instrument`).
- `ct.scanner_tools` (#451, Stage 6): `DesignTools` mixin: `list_scanners(maker)` (read-only; the
  catalogue's parts with mirror sizes, angle caps, rated beam), `add_scanner` / `insert_scanner(part_number,
  z_mm, light_to, mirror_index)`; `light_to` "+y" "-y" "+x" "-x" as the window's Orientation (-> rotation): `c.scanner_parts` places the tagged mirror(s); reply has
  `new_element_indices`; an unknown part is a `ValueError`. Roles and caps show in `get_design`'s mirror
  `scan`. Bench side: `raycrafter.scanner_methods` (`list_scanners`, `add_scanner(part_number, z_mm=None, ...)`
  and `insert_scanner`, returning the mirrors' `ElementInfo`s). `set_fast_scanner(element=None)` (both sides;
  None: automatic) sets the design's fast axis (`c.scanners.set_fast_scanner`).
- `ct.label_tools`: `DesignTools` mixin: `set_label`, `rename_assembly` (#109). Bench side:
  `raycrafter.label_methods`. `get_design` gives every element's `name` and `label`.
- `ct.window_tools`: `DesignTools` mixin: `add_window`, `set_window` (None keeps a setting),
  `list_window_options` (#189); `window_properties` gives `get_design` each lens's `is_window` /
  `window`. Bench side: `raycrafter.window_methods` (`ElementInfo.is_window`, `window_material`,
  `window_coating`; size is `clear_diameter_mm` / `thickness_mm`). A window stays `type` "lens".
- `ct.cube_tools`: `DesignTools` mixin: `add_beam_splitter_cube`, `set_beam_splitter_cube` (#592); `cube_properties` gives
  `get_design` a cube's `beam_splitter_cube` (null for others; `is_window` is true too). Bench side: `raycrafter.cube_methods`,
  `ElementInfo.beam_splitter_cube`.
- `ct.polarisation_part_tools`: `DesignTools` mixin: `search_polarisation_parts`, `add_polarisation_part` (#592, `c.polarisation_parts`). Bench side: `raycrafter.polarisation_part_methods` (`find_polarisation_parts`, `add_polarisation_part`, a list of snapshots).
- `ct.polarisation_tools`: `DesignTools` mixin: `add_polarisation_plate`, `set_polarisation_plate`, `set_source_polarisation`, `get_polarisation`, `set_source_power`, `get_light_on_target` (#592);
  `plate_properties` gives `get_design` a plate's `polarisation_plate`. Bench side: `raycrafter.polarisation_methods` (`polarisation()`, `source_polarisation`, `light_on_target()`, `source_power_mw`),
  `ElementInfo.polarisation_plate`. `ct.cube_tools` turns extinction ratios into shares, and tells the kind from the shares given.
- Rectangles (#23): `add_window`, `set_window`, `add_aperture`, `set_aperture` take `width_mm`, `height_mm` instead of
  `diameter_mm` (both kinds refused; one side alone keeps the other; `set_aperture` with no size opens). `get_design` gives
  `rectangle_mm` (an aperture also `is_open`), `ElementInfo` `shape` "rectangle", `width_mm`, `height_mm` as on the bench.
- A lens's sizes (#145): `clear_diameter_mm` (light) and `outside_diameter_mm` (glass; equal where one is known); a catalogue
  lens also `stated_clear_aperture_mm` where less is guaranteed than passes (Thorlabs). Light outside it: `get_summary` /
  `DesignSummary` `warnings`, `get_vignetting` `outside_clear_aperture` (`c.clear_aperture`).
- Black box (#266): a Whitebox part is a lens (`type` "lens", vendor "Whitebox") with
  `ElementInfo.is_black_box` / `get_design`'s `is_black_box` true (#278; the bench list says "black box" and, for a box with a vendor stop, "input stop Ø20 mm": `input_stop_diameter_mm`, #294; `reversed` and `facing`: which way round, #299); its refusals
  (beam wavelength, media beside it, Plossl) are the core's `ValueError`s. Rays outside its
  fit: `get_summary`'s and `DesignSummary`'s `warnings` (`c.black_box_notes.black_box_warnings`),
  which also name an immersion objective whose front's gap lacks its medium (`c.immersion`),
  and a glass at a wavelength outside its formula (`c.glass_path.extrapolated_index_warnings`).
- `ct.medium_tools`: `DesignTools` mixin: `set_gap_medium` (the gap behind an element; behind the
  last one the image gap), `set_source_medium`, `list_media` (#189). `get_design` gives each
  element's `medium_after`, `source.medium` and `image_medium` (`medium_properties`). Bench side:
  `raycrafter.medium_methods` (also `source_medium`, `image_medium`, `medium_label`;
  `ElementInfo.medium_after`). `raycrafter.material_info`: `MaterialInfo` for the lists.
  A material or medium is a name (a medium: any catalogue glass's too, #200), a label, or a custom model glass from `refractive_index` +
  `abbe_number` (+ `line` d or e): `c.materials.resolve_material` does that, `c.windows.named_coating`
  the coating; the tools only pass the arguments. `says_where_medium_ends`: decorator of every tool that
  puts an element on the bench (a new one needs it: `test_medium_on_empty_bench` checks the names).
- `ct.stop_tools`: `DesignTools` mixin: get and set the aperture stop; make the flds fill it.
- `ct.fold_mirror_tools`: `DesignTools` mixin: `add_mirror`, `insert_mirror`, `set_mirror` (fold
  mirrors and curved ones: `radius_mm` + concave, `conic`; in `set_mirror` a radius of 0 makes it
  flat, #373; `c.fold_mirrors`), `set_mirror_scan`, `set_scan_pattern` (#375, `c.scanners`;
  `get_design`: a mirror's `scan` (with `role`, `part`, `angle_limit_deg` = the part's cap; `control.tools.scan_properties`), a fld's `scan_angles_deg`, the design's `scan_pattern`;
  `ElementInfo.scan`, `FieldInfo.scan_angles_deg`), `get_position_in_space` (`c.fold_path`). `get_design` and
  `ElementInfo.kind`: "curved_mirror" for a curved one, with `radius_mm`, `conic`, `focal_length_mm`
  (an off-axis parabola, #376: `off_axis_deg`, `collimates`; f is the RFL, `get_design` adds `parent_focal_length_mm`;
  made only by `add_mirror` / `insert_mirror` with `part_number` (and `vendor`) for a catalogue OAP, #481 (no `off_axis_deg` or
  `reflected_focal_length_mm` parameters; `set_mirror` changes only its `turn_deg`, `collimates`, `label`): `get_design` and `ElementInfo` give
  its `part_number` and `vendor`, `search_lenses` finds the parts with `mirror` true, `add_lens` refuses them; on-axis catalogue mirrors, #534, the
  same way, with `radius_mm` and `conic` in `search_lenses`, and only `label` to change); `get_design`
  also gives a flat mirror's `offset_mm` (#369; set only by an instrument, not by `set_mirror`). Bench side:
  `raycrafter.fold_mirror_methods` (`add_mirror` also takes a `z_mm`, `insert_mirror`,
  `set_mirror`, `set_mirror_scan`, `set_scan_pattern`, `position_in_space`).
- `ct.obstruction_tools` (#374): `DesignTools` mixin: `add_obstruction`, `insert_obstruction`,
  `set_obstruction` (`c.obstructions`); `get_design` type "obstruction" with its body and vane
  keys, `ElementInfo` `height_mm`, `centre_x_mm`, `centre_y_mm`, `vane_*`. Bench side:
  `raycrafter.obstruction_methods`.
- `ct.mirror_tools`: the light guide and the beam profile, not fold mirrors. `DesignTools` mixin: `set_light_guide` (#330; `get_design["light_guide"]`, `Bench.light_guide`), `set_beam_profile` (also its `fill_factor`; Bench side:
  `field_methods`). The colour rule (#284, optics.md): `get_design` and `Bench.colour_rule_automatic` say if
  it follows the fields; `set_colour_rule("auto")` turns that on. `set_field_wavelengths([nm, ...])` (Bench and MCP, #137) crosses every
  angle with every wavelength (`ct.field_tools`, `field_methods`).
- EP (#245): `ct.plane_tools` `set_evaluation_plane` (z, or none: where it last was),
  `couple_evaluation_plane`, `move_evaluation_plane_to_nearest_focus`; `get_design`'s
  `evaluation_plane` (`separate`, `z_mm` in use, `chosen_z_mm`; `evaluation_plane_properties`). Bench:
  `raycrafter.plane_methods` `evaluation_plane` (property: z or None; set None to couple),
  `separate_evaluation_plane`, `move_evaluation_plane_to_nearest_focus`. Bench's follow analyses take
  `Bench._evaluated` (= `evaluated_state(_state)`); `summary`'s spot sizes, Airy radii and chief rays follow
  it too (`DesignSummary.evaluation_plane_z_mm` says so, None while coupled; `get_summary` likewise), its
  first-order values and f-number stay on `_state`; teaching overlays, collimation, glass,
  back aperture and footprint diagram stay on `_state`. `plot` follows through `draw_named_plot`.
- `ct.tools` `put_source_on_focus` (#279; `Bench.put_source_on_focus` in `gap_methods`, returns the SP's z): SP, or
  the scanner in front of every lens (#501), onto the first lens's F (with a phantom its emitter)
  (`c.focal_links.put_source_on_focus`). `autofocus`'s refusal may be a
  `c.focusing.SourceOffFocusError` (still a `ValueError`; over the link it arrives as one).
- `ct.plane_tools`: `DesignTools` mixin: `get_key_planes`, `move_element_to`,
  `set_image_radius` (0 = flat; one radius = bowl, or tangential + sagittal; `get_design` has
  `image_tangential_radius_mm` / `image_sagittal_radius_mm`, null when flat; optional `conic`,
  `aspheric_coefficients` for a bowl, #195, as `image_conic` / `image_aspheric_coefficients`), `set_image_semi_aperture`
  (0 = none; `get_design` has `image_semi_aperture_mm`; `Bench.set_image_semi_aperture`). A beam's
  vignetting factors are in `get_design`'s fields and `get_ray_fan` has `sagittal_pupil_position`.
- `ct.analysis_tools`: `DesignTools` mixin: the curve getters (MTF, ray fan, through-focus,
  field curvature, distortion); `json_number`. `get_mtf(geometric)` / `get_polychromatic_mtf(geometric)` and
  `Bench.mtf(geometric=)` / `polychromatic_mtf(geometric=)` give the geometric MTF (#551; `geometric` in the result);
  `Bench.mtf(frequencies=)` / `get_mtf(frequencies_cycles_per_mm=)` give it at those frequencies, worked out at each (#578;
  `get_mtf` then returns all of them, unthinned);
  `get_psf` and `get_wavefront_vs_field` give `strehl_bound` where too aberrated. With a light guide every getter of an analysis
  of one fld gives empty lists and `note` = `LIGHT_GUIDE_REASON`, and `Bench`'s methods results
  with that `unavailable_reason`: the rule is in `c` (#331, analyses.md). `get_summary` then
  gives `core_image` and no `spots`; `Bench.summary` empty per-field lists and
  `core_image_rms_radius_um` / `core_image_centroid_mm` (both from `c.design_summary`, #520).
- `ct.named_design_tools`: `DesignTools` mixin: `list_designs`, `save_design`, `choose_design`,
  `edit_design`, `remove_design`, `compare_designs`; link-only `get_named_design_states` (for
  `Bench.write_comparison`).
- `ct.collimation_tools`: `DesignTools` mixin: `get_collimation`.
- `ct.glass_tools`: `DesignTools` mixin: `get_transmission`, `get_light_delivered` (#301, `c.collection`),
  `get_dispersion`. Bench side: `raycrafter.glass_methods` (`transmission`, `light_delivered`, `dispersion` and
  their spectra; local, on a copy).
- `ct.image_tools`: `DesignTools` mixin: `get_image_simulation` (a dict: `png_base64`, `pixel_um`, `spots_smaller_than_pixel`; `m.server`
  gives the picture as an image, then the numbers); `get_star_field`, `get_star_test` (#379: the results' `summary()`; the
  pictures by `get_plot`; background tools); `get_eyepiece_view` (#417: a PNG of
  `r.star_figures.draw_eyepiece_view`, wrapped by `m.server`; background tool). Bench side:
  `raycrafter.image_methods` (`image_simulation`, `star_field`, `star_test`, `eyepiece_view`).
- `ct.polychromatic_tools`: `DesignTools` mixin: `get_polychromatic_spot`,
  `get_polychromatic_mtf`, `get_focal_shift`. Bench side: `raycrafter.polychromatic_methods`.
- `ct.tolerance_tools` (#252): `DesignTools` mixin: `get_tolerances`, `set_tolerances` and
  `set_element_tolerances` (editing: the saved set; `mount=` a key of `c.mount_presets`, #259, also in the runs), `run_tolerance_analysis` (any input changed
  for one run, `c.tolerances.with_tolerances`; `c.tolerance_advice.result_and_advice`, every
  build's values only with `include_builds`), `evaluate_errors` (what-if, element keys as text,
  `c.perturbation.errors_from_plain`), `write_tolerance_report`. The last three are background
  tools, with `ct.link.EXTRA_TIMEOUTS_S` for the long ones; `OWN_WORKER_TOOL_NAMES` (the
  analysis, the report) run in a worker of their own (`g.agent_link.AgentLink.process_for`), so
  other background tools are not kept waiting. Bench side:
  `raycrafter.tolerance_methods` (`tolerances`, `set_tolerances`, `set_element_tolerances`,
  `tolerance_analysis` -> `ToleranceResult`, `tolerance_advice`, `what_if`,
  `write_tolerance_report`; analyses run locally on `_state()`).
- Several gaps at once (#593, `c.gap_search`): `ct.gap_search_jobs` `GapSearchJobs`, worker `ct.gap_search_worker`;
  `m.server` publishes `start_gap_search`, `gap_search_status`, `gap_search_result`, `cancel_gap_search`
  (`GAP_SEARCH_TOOL_NAMES`), as for tolerance jobs. Only the window stops one with the best so far (`finish_early`: a
  file the worker looks for before each trial). `ct.gap_search_tools`: `request_for`, `result_to_plain`, and the
  editing tool `apply_optimised_gaps(task, gaps, design)`, one undo step. Bench side: `raycrafter.gap_search_methods`
  `optimise_gaps` (runs locally, `stop` and `progress` callables). `ct.background_jobs` `BackgroundJobs`: what both kinds share;
  a window has a worker stand by with `keep_ready` until `let_go` (loading OL takes some 10 s); agents' jobs do not.
- A better lens in the place of one (#593, `c.lens_swap`): `ct.lens_swap_jobs` `LensSwapJobs` (`finish_early`: a stop
  file), worker `ct.lens_swap_worker` (sends `best_so_far` with its progress, which `status` gives as data); `m.lens_swap_tools` `lens_swap_job_tools`: `start_lens_swap_search`,
  `lens_swap_search_status`, `lens_swap_search_result`, `finish_lens_swap_search`, `cancel_lens_swap_search`. `ct.lens_swap_tools`:
  `swap_request_for`, `swap_result_to_plain`, and the editing tool `apply_lens_swap(element, found_design, task,
  design)`, one undo step. Bench side: `raycrafter.lens_swap_methods` `find_better_lenses`, `apply_lens_swap`.
- A tube lens from catalogue lenses (#593 recipe E, `c.tube_lens_search`, catalog.md): `ct.tube_lens_jobs`
  `TubeLensJobs` (`start(request, save_folder)`, `finish_early`: a stop file, the result follows with the best so
  far; `close` removes the temporary folder of the project files, but for one saved again), worker `ct.tube_lens_worker` (saves every design as a project). `m.tube_lens_tools` `tube_lens_job_tools`:
  `start_tube_lens_search`, `tube_lens_search_status`, `tube_lens_search_result`, `finish_tube_lens_search`,
  `cancel_tube_lens_search` (`TUBE_LENS_TOOL_NAMES`), published by `m.server`. They need no design and change none: a
  found design is opened with `load_project(project_file)`, so the window's link needs nothing new. Bench side:
  `raycrafter.tube_lens_methods` `find_tube_lens` (runs locally, `progress` and `stop` callables) -> `TubeLensResult`,
  `open_found_design`.
- A scan lens (#593 recipe C, `c.scan_lens_search`, catalog.md): the same with `ct.scan_lens_jobs` (`ScanLensJobs`, a
  `TubeLensJobs` of another `KIND`), `ct.scan_lens_worker` (`tube_lens_worker.answer_search`), `m.scan_lens_tools`
  (`SCAN_LENS_TOOL_NAMES`), `raycrafter.scan_lens_methods` `find_scan_lens`; `open_found_design` opens its designs too.
- A scan lens and a tube lens together (#593, `c.relay_search`, catalog.md): the same: `ct.scan_relay_jobs` `ScanRelayJobs`,
  `ct.scan_relay_worker`, `m.scan_relay_tools` (`SCAN_RELAY_TOOL_NAMES`), `raycrafter.scan_relay_methods` `find_scan_relay`. The
  project of a design of either scan search has the scanner on the bench, and the fixed beams as second named design (`bench_designs`).
- A beam expander (#593, `c.expander_search`, catalog.md): the same again: `ct.beam_expander_jobs` `BeamExpanderJobs`,
  `ct.beam_expander_worker`, `m.beam_expander_tools` (`BEAM_EXPANDER_TOOL_NAMES`), `raycrafter.beam_expander_methods`
  `find_beam_expander`. The tube lens, scan lens, expander and lens swap searches take the limits of `c.search_limits` as flat arguments (requests cross as `asdict`), and all but the lens swap `adjustments=False` to leave out what to make adjustable. All searches judged by builds take `build_errors` (a dict, `build_limits.limits_given`), as the light collection searches do.
- A source collimated and an object imaged (#618, bench.md): as the tube lens search: `ct.collimator_jobs` `CollimatorJobs`, `ct.collimator_worker`,
  `m.collimator_tools` (`COLLIMATOR_TOOL_NAMES`); `ct.imaging_lens_jobs` `ImagingLensJobs`, `ct.imaging_lens_worker`, `m.imaging_lens_tools`
  (`IMAGING_LENS_TOOL_NAMES`). Tests `test_finite_source_jobs`. `raycrafter.finite_source_methods`
  `find_collimator`, `find_imaging_lenses` -> `TubeLensResult` (run locally); `open_found_design` opens their designs.
- The light collection search (#593 recipe A, collection.md): `ct.collection_search_jobs` `CollectionSearchJobs` (`start(scene, threads,
  time_limit_s)`, `finish_early`; temporary folder as `TubeLensJobs`, whose `note_times_when_found` and `remove_unless_saved_again` it
  uses), worker `ct.collection_search_worker`. `m.collection_search_tools` `collection_search_job_tools` (`COLLECTION_SEARCH_TOOL_NAMES`):
  `start_collection_search`, `collection_search_status`, `collection_search_result`, `finish_collection_search` (ends with the best so
  far), `cancel_collection_search`; a design is opened with `load_project(project_file)`. Bench side: `raycrafter.collection_search_methods`
  `find_collection_lenses` (runs locally, on threads); `open_found_design` opens the designs of all these searches.
- The search window's searches (#593; `g.search_actions`, gui.md): `ct.lens_search_jobs` `LensSearchJobs` (one `BackgroundJobs`
  for every kind of search, so that one worker stands by for all), `joined_searches` -> `WorkerSearch` / `WorkerRun` (a
  `Search` and a `RunningSearch` of `c.search_report`), worker `ct.lens_search_worker` (`RUN`: which adapter each form has). It
  sends `SearchProgress` as `news` of its progress lines (`BackgroundJobs.news`), the drawing of the best design only
  when that is new. Designs travel as `state_to_dict` data, with no project files; the worker says what code it ran (`made_with`), which
  may be newer than the window's. Tests `test_search_adapters`.
- Long tolerance runs over MCP (#256): `ct.tolerance_jobs` `ToleranceJobs` (no Qt, no MCP library)
  and its worker `ct.tolerance_job_worker` (a `WorkerProcess` per job; it writes no report, so it
  does not use `r.tolerance_process`). `m.server` publishes `start_tolerance_analysis` (the
  analysis's arguments; copies the design at once, the window's by `get_state`, via
  `ToleranceTools.changed_design`), `tolerance_status` (state, progress_percent, doing,
  elapsed_s, estimated_remaining_s, a guess from the pace), `tolerance_result` (the same dict as
  `run_tolerance_analysis`) and `cancel_tolerance_analysis` (kills the worker); they are the
  server's own (`TOLERANCE_JOB_TOOL_NAMES`), not in `TOOL_NAMES`, and the jobs live in the MCP
  server process, not the window. Two at a time, 20 finished ones kept; `close` (on exit,
  `atexit`) kills every worker. `run_tolerance_analysis` stays synchronous for runs under
  about 30 s (a client's timeout is often 60 s). Progress is a fraction, not builds done:
  the core reports a fraction of all work. Not done: MCP progress notifications.
- The open search results (#608): `get_open_search_results(search, include_curves, include_past, designs)` (`ct.search_results_tools`
  `SearchResultsTools`; read-only, instant, not background; `Bench.open_search_results` in `raycrafter.search_results_methods`).
  `ct.search_results_view`: a front end gives a `SearchSnapshot` (`FinishedSearch`, `RunningNow`, `FailedSearch`) through
  `DesignTools.search_source`, and `describe_open_searches` makes the answer: what is on the screen, or else the newest
  (`plain_report`: `SearchReport` without drawings; a new field of it comes through by itself), and `available`, all there is. Kept
  under 20,000 characters for ten designs (a test): in full only the best and the selected design, or those of the keys in `designs`
  (`["all"]`); the rest `_in_brief`; a note of every design once; `not_in_this_answer` says what is left out. No NaN, six digits.
  Window: `g.open_searches`. No window: `of_jobs`, the newest finished job of each `BackgroundJobs` that the server has, but
  the tolerance jobs; its `report` is that job's `result`, not a `SearchReport`, in brief if it is long (`_job_report`). `stale` (`is_another_bench`) only for a search
  that began with the bench: neither that bench nor one of its designs is there now. Past searches (bench.md) only with
  `include_past`, their files read only when one is chosen by its `id`.
- The open tolerance report (#295): `ct.tolerance_report_view` (`OpenToleranceReport`, `ReportSnapshot`,
  `describe_open_report`, `without_builds`, `design_changes`) and `get_open_tolerance_report(include_builds)`
  (`ToleranceTools`; read-only, instant, not background; `Bench.open_tolerance_report`). The answer is
  `report_open`, `stale` / `stale_reason` / `changed` and `result`, which is exactly `run_tolerance_analysis`'s dict
  (settings are `result["tolerance_set"]`; `without_builds` is the one place `per_build` is dropped, also for
  `tolerance_result`). The tool asks `DesignTools.report_source` (a callable giving a `ReportSnapshot`) what the front end
  holds, and compares that report's design with `state_to_dict(model.state)` now: stale if a key in `_CHANGE_WORDS`
  differs (the tolerance set too; not the selected field, rays, labels, colours, element ids: the tolerance set's own entries
  are compared by element position, so reopening the design is no change). Window: `g.tolerance_actions`
  keeps the last finished run's numbers, or those of the saved report reopened since (read
  from its page, `r.tolerance_data`, #296; `ReportSnapshot.unreadable_file` for one without) (kept while a newer run is under way, and after one is cancelled or fails; a run
  under way adds `running`), wired in `g.agent_link.AgentLink`. No window: `m.server.build_server` points `report_source` at
  `ToleranceJobs.report_snapshot` (newest done job, whose design is the one before its per-run settings; its per-build
  values only if the job was started with `include_builds`). Headless `Bench`: none. Over the link the window is the one
  that owns the endpoint file (the newest started); each window has its own report. Not done: the browser page itself may
  have been closed, which RayCrafter cannot know.
- `ct.phantom_tools` (2p_tissue_phantom #14 #15 #18 #19): `DesignTools` mixin: `set_tissue_phantom` (returns
  `warnings`), `clear_tissue_phantom`, `set_emitter` (editing; `c.phantom_settings`); `get_scattered_collection`,
  `get_scattered_rays_at` (plane by z or element index/id), `export_scattered_rays` (read-only, background; the
  first in `OWN_WORKER_TOOL_NAMES`; all three in `ct.link.EXTRA_TIMEOUTS_S`). `phantom_properties` gives `get_design`
  `tissue_phantom` and `emitter` (`is_default`). Bench side: `raycrafter.phantom_methods` (`tissue_phantom`, `emitter`,
  setters; `scattered_collection`, `scattered_rays_at` (also an element's name), `export_scattered_rays` run locally on
  `_state()`; the setter's warnings are `UserWarning`s).
- `ct.wavefront_tools`: `DesignTools` mixin: `get_psf` (`far_field` and `focal_length_mm` for light that leaves parallel, #596), `get_two_photon_spot` (#595), `get_scan_map` (#645), `get_wavefront_vs_field`, `get_seidel` (#323:
  `compute_seidel(...).to_dict()`: per surface and sums, S1-S5 CL CT mm + W040..W311 waves, `lens_notes`, `field_notes`, `note`
  = why none; read-only, in `READ_ONLY_TOOL_NAMES`, which the MCP server publishes), `get_zernike`
  (#504: `ZernikeResult.to_dict()`, `note` = why none). Bench side:
  `raycrafter.wavefront_methods` (`psf`, `wavefront_vs_field`, `scan_map`, `seidel` -> `SeidelResult`, `zernike` ->
  `ZernikeResult`).
- `ct.sweep_tools`: `DesignTools` mixin: `get_footprint` (the field of view), `get_rms_vs_field`,
  `get_back_aperture`, `set_back_aperture`, `get_footprint_diagram` (any surface, #238). Bench:
  `footprint_diagram`, `footprint_surfaces`.
- `m.server`: publishes `DesignTools` over MCP (`build_server`, `main` = `raycrafter-mcp`). With no window, a lock
  (`_headless_tool`) lets one call at a time use the design, as the SDK runs calls on threads of their own; the tools in
  `OWN_WORKER_TOOL_NAMES` hold it only to copy the design, the tolerance jobs' status, result and cancel never (#519).
- `ct.tool_process`: `ToolProcess` (+ `design_snapshot`): the analyses in
  `ct.tool_names.BACKGROUND_TOOL_NAMES`, called over the link, run on a copy of the window's design in
  a worker process, so the window does not freeze (#127).
- `raycrafter.worker_process`: `WorkerProcess`, `run_worker`: a second Python process fed lines
  of JSON; used by `ct.tool_process`, `r.report_process` and `r.tolerance_process`. A long job may
  send `progress_line`s before its reply (`exchange(on_progress=...)`, #252).
- `ct.link`: localhost HTTP link (`LinkServer` in the window, `LinkClient` in MCP/Bench), port and
  token in `~/.raycrafter/agent_link.json` (`RAYCRAFTER_LINK_FILE` overrides; tests point it
  nowhere). The same server answers a browser: `GET /open?token=<browser token>&file=<repo path>` (#292, "Open in
  RayCrafter" on the evaluation site). Its `browser_token` is separate from the agent token, is never in the endpoint
  file (it is in the URL fragment Help > Comparison with Zemax (web) opens) and does not unlock `/call`; the agent token
  does not unlock `/open`. Only GET, `Host` must be the server's own, no CORS header in any reply.
- `ct.design_download`: what `/open` fetches: `check_repository_path` (only `[A-Za-z0-9._+() -]` parts, no `..`/`.`/empty
  part, ends `.raycrafter`), `design_url` (fixed base `EVALUATION_SITE_URL`; `RAYCRAFTER_EVALUATION_BASE` replaces it,
  **tests only**), `download_design` (5 MB cap, 20 s, no redirects). `g.agent_link.AgentLink.open_from_browser` downloads
  on the server thread, then `g.file_actions.FileActions.open_downloaded_design` runs on the GUI thread (asks about
  unsaved changes, `ProjectFileError` -> reason in the browser page; the design has no project file).

## Call chain
`Bench` / MCP tool -> `DesignTools` -> (headless: own OM) or (connected: `LinkClient` ->
`g.agent_link` -> window's `DesignTools` on the Qt thread -> window redraws as for a drag).
A background tool instead: Qt thread only takes `design_snapshot` -> `ct.tool_process` worker
(status bar: `g.agent_activity`).

## How to add an operation
OM method first (bench.md) -> `DesignTools` method (docstring = what the agent sees) -> add its
name to `READ_ONLY_TOOL_NAMES` or `EDITING_TOOL_NAMES` in `ct.tool_names` (editing ones make the
window redraw; `m.server` publishes `TOOL_NAMES`); a read-only one that can take long (more than
about 0.1 s, or growing with a size argument) also to `BACKGROUND_TOOL_NAMES` -> `Bench` method in `api` or a mixin ->
tests in `test_mcp_tools` and `test_api`. Rules stay in `c`; never re-check them here.
New element or fld property (e.g. `angle_x_deg` / `offset_x_mm`, #210, in `set_field`, `FieldInfo`,
`field_properties`, `FIELD_PROPERTY_NAMES`; `round_across_beam`, #208, a bool: `set_field_value`'s
`FLAG_ATTRIBUTES`; `Bench.set_field` sends it as a bool): also `_element_properties` (`ct.tools`) / `field_properties` +
`FIELD_PROPERTY_NAMES` (`ct.field_tools`) and `ElementInfo` / `FieldInfo` filled by `_element_info` /
`_field_info` (`api`). New plot: `PLOT_KINDS` (report3d.md); tests draw every kind, so one that
needs something on the bench must be set up in them.

## Rules and pitfalls
- A method that takes an element takes `element: int | str` (index or id, bench.md) and
  resolves it with `DesignTools._element_index`; `Bench` sends it with `plain_reference` and
  returns the snapshot with `Bench.element`. Results report indices (`new_element_index`, ...);
  `get_design` gives each element's `id`. -1 still means the source gap in `optimise_gap`.
- A tool that places the IP itself (`set_image_z`, `autofocus`, `set_gap` behind the last element, `optimise_gap` to
  focus) calls `self.image_plane_placed()` after the edit: the window then switches "Lock focus" off and adds to the
  reply's `notes` (#515, `g.agent_link`). A reply that is a whole design (`get_design()` plus keys) is brought up to date with the refocus there.
- No undo for agents/scripts (Rob's choice). File access unrestricted.
- A background tool runs in another process on a copy: it may read only the bench and the named
  designs (`design_snapshot`), and must change nothing. Editing tools (`optimise_gap`,
  `autofocus`, `save_step`) still run on the Qt thread.
- Requests that make no sense raise `ValueError` with an explanation.
- With fold mirrors every z in `get_design` and `ElementInfo` is along the path (the design stays
  straight); only `get_position_in_space` / `Bench.position_in_space` gives space. A tool that
  edits settings takes them as explicit keyword parameters, None = leave as it is (not
  `**kwargs`: docstrings and MCP schemas need the names). The MCP SDK drops an unknown
  argument name; `m.server.StrictServer` refuses it for every tool (naming the nearest and the valid ones), but not what
  clients add themselves (a leading `_`, `CLIENTS_OWN_ARGUMENTS`); the schemas do not forbid extra names, so such clients still pass their own check. `Bench` raises `TypeError`. The exception is an
  instrument's inputs (`add_instrument`, `set_instrument_inputs`, #377): one dict by name, as each
  kind has its own inputs; `list_instrument_kinds` gives their schema, and an unknown name raises
  `ValueError` (`InstrumentKind.checked_inputs`).
- `ElementInfo` fields only a mirror has (`incidence_deg` ... `length_mm`) are None for other
  elements; `get_design` gives a mirror's keys by `_element_properties` and a top-level `folded`.
- Only `m.server` imports the `mcp` library (a default dependency); `ct` never imports `m`.
- `m.server` must print nothing to stdout (it is the MCP channel).

## Log
In `log/scripting.md`: read it only before changing or reversing a decision; add new entries there.
