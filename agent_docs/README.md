# agent_docs: read first

Agent-facing map of RaCr. Terse by design. Humans: see `AGENT_WORKFLOW.md`.
Workflow rules are in `CLAUDE.md` ("Agent workflow"); this file is the index.

## Abbreviations

| Abbr | Means |
|---|---|
| RaCr | RayCrafter |
| OL | Optiland (pinned; see `optiland_fix.md`) |
| `c.` `g.` `r.` `l.` `m.` `ct.` | `raycrafter.core` `.gui` `.report` `.lenscatalog` `.mcp_server` `.control` |
| OM | `c.model.OpticalModel` |
| OS | `c.state.OpticalState` |
| MW / SV | `g.main_window.MainWindow` / `g.side_view.SideView` |
| SP / IP | source plane (`OS.source_z`, where fields are defined) / image plane (`OS.image_z`) |
| EP | evaluation plane (`c.evaluation_plane`): where the image-plane analyses are worked out; the IP unless separate |
| PP | principal plane |
| fld / asm | field (a beam or an object point) / assembly |
| fast / slow path | work done on every change / only after changes settle or the drag ends |
| #N | GitHub issue N |
| D: W: X: N: | (in logs) Decision / Why / Supersedes / Note |
| Rob | project lead; "Rob agreed" = he approved |

Dates: YYMMDD. `(?)` marks a statement not checked against the code.

## Topics: every module belongs to exactly one

| Topic | Owns | Read for |
|---|---|---|
| `optics.md` | `c.optic_builder` `c.optic_apertures` `c.ray_launch` `c.field_launch` `c.stop_aiming` `c.compiled_trace` `c.work_sharing` `c.sharing_worker` `c.aim_memory` `c.aiming` `c.aim_maps` `c.light_guide` `c.beam_profile` `c.fields` `c.field_names` `c.all_fields` `c.field_colours` `c.prescription` `c.materials` `c.glass_catalogues` `c.model_glass` `c.perturbation` `c.plate_tilt` `c.black_box` `c.black_box_inverse` `c.interaction_paraxial` `c.black_box_notes` `c.aberrated_lens` `c.aberrated_lens_fit` `c.objective` `c.objective_field_limit` `c.objective_design` `c.sct_design` `c.hubble_design` `c.diesel2p_design` `c.objective_optiland` `c.mirror_optiland` `c.off_axis_parabola` `c.scanners` `c.scanner_face` `c.scanner_optiland` `c.cylinders` `c.cylinder_focus` `c.cylinder_optiland` `c.section_view` | building the OL system, build errors (decentre, tilt, wedge) for tolerancing, launching rays, fields, the light guide (fibre end), the beam profile, glass, materials offered by name, wavelengths, the paraxial lens with aberrations, the datasheet objective, the curved mirror and off-axis parabola traced unfolded, scanning mirrors part way along the path and their fields, cylindrical lenses turned about the axis (#365), a refractor's objective designed from its aperture and focal ratio (#420), an SCT's corrector and mirrors designed from its aperture and focal ratios (#421), the Hubble's prescription and focus (#422), the Diesel2p mesoscope's prescription |
| `analyses.md` | `c.analysis` `c.transmitted_beam` `c.trace_agreement` `c.spots` `c.mtf` `c.mtf_points` `c.mtf_pupil` `c.geometric_mtf` `c.distortion` `c.field_sweep` `c.collimation` `c.focal_rays` `c.two_photon` `c.two_photon_light` `c.two_photon_images` `c.two_photon_samples` `c.stopped_rays` `c.axial_focus` `c.overlays` `c.glass_path` `c.transmission` `c.face_reflection` `c.ray_losses` `c.polarisation` `c.light_on_target` `c.source_power` `c.dispersion` `c.vignetting` `c.clear_aperture` `c.wavefront` `c.pupil_wave` `c.reference_sphere` `c.summed_sphere` `c.wavefront_results` `c.own_focus` `c.focal_bow` `c.scan_map` `c.scanned_judge` `c.error_sources` `c.thin_lens_note` `c.far_field` `c.strehl_bound` `c.rim_diffraction` `c.ideal_lens_path` `c.sine_lens` `c.polychromatic` `c.beam_crossing` `c.image_simulation` `c.image_shadows` `c.focus_curves` `c.availability` `c.design_summary` `c.light_guide_image` `c.pupil_fit` `c.rim_quadrature` `c.pupil_quadrature` `c.shifted_pupil` `c.cut_pupil_quadrature` `c.best_focus` `c.spot_pupil` `c.shadow_quadrature` `c.grid_trace` `c.pupil_light` `c.pupil_grid_map` `c.light_cut_policy` `c.seidel` `c.seidel_chief_ray` `c.wavefront_map` `c.zernike` `c.encircled_energy` `c.telecentricity` `c.footprint_diagram` `c.alignment_card` `c.pupil_density` `c.height_colours` `c.tangent_plane` `c.star_field` `c.star_test` `c.vane_shares` `c.ray_fan_vanes` `c.cylinder_wavefront` `c.light_sheet` `c.eyepiece_view` `c.sky_picture` `c.eyepiece_sky` `c.seeing` `c.double_stars` `c.jupiter` `c.jupiter_view` `raycrafter.red_spot_fetch` | spot, through-focus, MTF, ray fan, field curvature, f-number, distortion, footprint, back aperture, RMS against field angle, collimation, rays through focus, teaching overlays, transmission, pulse dispersion, vignetting and relative illumination, wavefront (RMS over a cut pupil), PSF and Strehl ratio (a bound where too aberrated, #551; an angle for light that leaves parallel, #596), the note on a rim far from the pupil whose own diffraction they leave out (#581), the geometric MTF, all wavelengths together (spot, MTF, focus shift), where scanned beams cross, image simulation, which analyses mean anything for a design, Seidel coefficients, wavefront map and OPD fan, encircled energy, angle of incidence on the image (telecentricity), footprint diagram on any surface, the light on an alignment card (#448), the pupil amplitude that conserves energy (PSF and MTF weights), rays coloured by pupil height (spot rings, fan points), star pictures (a field of stars, the star test), thin spider vanes and an obstruction's edge in the PSF, MTF and encircled energy, a ray fan along a vane, the wavefront with a cylindrical lens, the eyepiece view of double stars and Jupiter with seeing (#417), adding an analysis |
| `tolerancing.md` | `c.tolerancing` `c.tolerance_analyses` `c.tolerance_terms` `c.tolerance_coverage` `c.mirror_errors` `c.tolerance_advice` `c.tolerance_adjustments` | tolerance analysis: sensitivity, holder spec, Monte Carlo |
| `collection.md` | `c.bench_tolerances` `c.detector_window` `c.collection_build_errors` `c.collection_photons` `c.collection_builds` `c.collection` `c.ray_export` `c.tissue_scattering` `c.scattered_collection` `c.scattered_flux` `c.scattered_rays_at` `c.scattered_paths` `c.phantom_footprint` `c.collection_scene` `c.collection_trace` `c.collection_problem` `c.collection_bounds` `c.collection_search` `c.collection_triples` `c.collection_growth` `c.collection_sizes` `c.collection_into_guide` `c.collection_phantom` `c.collection_words` `c.collection_results` | light delivered to a detector (collection paths), tissue phantoms: scattering and the light from them through the optics, ray export, the search for the lenses that deliver most light (#593 recipe A) |
| `bench.md` | `c.source_forms` `c.turned_design` `c.sealed_parts` `c.collimator_adapter` `c.imaging_request` `c.imaging_task` `c.imaging_triples` `c.collimator_request` `c.imaging_search` `c.imaging_adapter` `c.__init__` `c.state` `c.state_elements` `c.state_fields` `c.model` `c.model_guards` `c.model_analyses` `c.model_files` `c.placement` `c.apertures` `c.fold_mirrors` `c.mirror_outline` `c.scanner_parts` `c.scan_fold_plane` `c.obstructions` `c.windows` `c.beam_splitter_cube` `c.polarisation_plates` `c.polarisation_parts` `c.arm_clashes` `c.lens_coating` `c.correction_collar` `c.media` `c.immersion` `c.phantom_settings` `c.emitter_points` `c.emitter_view` `c.stated_aperture` `c.detector` `c.detector_parts` `c.image_surface` `c.image_optiland` `c.stop` `c.back_aperture` `c.key_planes` `c.evaluation_plane` `c.moving` `c.image_gives_way` `c.gaps` `c.assemblies` `c.plossl` `c.instruments` `c.instrument_kinds` `c.opening_view` `c.relay_4f` `c.beam_expander_parts` `c.part_focus` `c.tunable_lens` `c.newtonian` `c.refractor` `c.sct` `c.hubble` `c.parabolic_scan_engine` `c.diesel2p` `c.twinkle` `c.eyepieces` `c.telescope_fields` `c.replacement` `c.gap_optimisation` `c.design_request` `c.design_form` `c.search_form` `c.search_forms` `c.better_lens_form` `c.search_scanners` `c.scan_relay_form` `c.scan_relay_adapter` `c.lens_swap_adapter` `c.search_objective` `c.search_curve` `c.search_sketch` `c.search_report` `c.own_design` `c.own_design_parabolas` `c.own_design_judged` `c.own_design_collected` `c.own_design_phantom` `c.own_design_adapter` `c.search_adapter` `c.tube_lens_adapter` `c.collection_adapter` `c.collection_bench_form` `c.design_check` `c.design_fingerprint` `c.build_fingerprint` `c.saved_searches` `c.search_coverage` `c.past_search_words` `c.gap_descent` `c.gap_trials` `c.first_order_gaps` `c.gap_search` `c.lens_swap_request` `c.lens_swap_first_order` `c.lens_swap_sieve` `c.lens_swap_sifting` `c.lens_swap_limits` `c.lens_swap` `c.lens_swap_bench` `c.lens_swap_result` `c.focusing` `c.focal_links` `c.history` `c.examples` `c.named_designs` `c.labels` `c.tolerance_set` `c.tolerances` `c.mount_presets` `c.strehl_adapter` `c.remote_focusing` `c.remote_focus_bench` | any edit to the bench: place, move, catalogue scanners on the bench (#451), gaps, locks, windows, coatings given to lenses (#316), an objective's correction collar, immersion media, autofocus, planes on focal points, the evaluation plane (EP), asm, Plossl, live instruments (#377), remote focusing (#605), telescope eyepieces (#419), a telescope's fields (#459), replace, optimise gap, several gaps at once for a task with targets, a lens swapped for a better one (#593), undo, names of elements and asm, the design's tolerance set |
| `return_pass.md` | `c.return_pass` `c.return_pass_edits` `c.return_pass_errors` | light a mirror sends straight back through the same lenses (#588): the rule, the generated elements, and what every kind of edit does with them |
| `catalog.md` | `l.polarisation_parts` `l.*` `c.lens_support` `c.lens_file_reader` `c.lens_shapes` `c.lens_shape_arrays` `c.oriented_lenses` `c.fast_trace` `c.mounting_loss` `c.search_pupil` `c.lens_search` `c.searched_design` `c.found_on_bench` `c.tube_lens_request` `c.tube_lens_result` `c.tube_lens_distance` `c.tube_lens_search` `c.scan_lens_*` `c.search_limits` `c.build_model` `c.quick_builds` `c.single_errors` `c.build_limits` `c.scanner_setting` `c.assembly_errors` `c.lens_swap_builds` `c.scanner_figures` `c.image_scene` `c.adjustments` `c.lens_counts` `c.search_finish` `c.expander_*` `c.relay_task` `c.relay_combinations` `c.wavelength_uses` `c.report_in_use` `c.relay_lists` `c.relay_measures` `c.relay_request` `c.relay_result` `c.relay_search` `c.relay_symmetric` `c.relay_plossl` `c.relay_to_buy` `c.diode_windows` `c.user_parts` `c.singlet_design` `c.mirror_design` `c.oap_parts` `c.parts_list` `scripts/make_catalogs.py` `scripts/measure_scanners.py` `scripts/make_oap_catalogue.py` `scripts/make_mirror_catalogue.py` | lens catalogue, lens selection, the table of lens shapes for searching many lenses at once and the searches for a tube lens, a scan lens, both together and a beam expander among them (#593), user parts, glass singlets and curved mirrors designed from f and diameter, scanner catalogue (#451), catalogue off-axis parabolas (#481) and mirrors (#534), collimating aspheres placed with their laser diode window (#144) |
| `files.md` | `c.project_file` `c.project_elements` `c.project_fields` `c.project_values` `c.zmx_import` `c.zmx_import_grouping` `c.zmx_import_catalogue` `c.zmx_import_surfaces` `c.zmx_import_apertures` `c.zmx_import_lenses` `c.zmx_import_fields` `c.zmx_import_stop` `c.zmx_import_object` `c.zmx_import_media` `c.zmx_media` `c.zmx_glass_range` `c.zmx_unfold` `c.zmx_fold_outline` `c.zmx_fold_angles` `c.zmx_return_tilt` `c.zmx_cube` `c.zmx_errors` `c.zmx_optiland_text` `c.zmx_folds` `c.zmx_galvo` `c.zmx_scanner` `c.zmx_configurations` `c.zmx_plate` `c.zmx_export` `c.zmx_export_fields` `c.zmx_fold_export` `c.zmx_obstructions` `c.zmx_curved_mirror` `c.zmx_off_axis_mirror` `c.zmx_left_out` `c.zmx_emitter_points` `c.zmx_system_lines` `c.zmx_toroid` `c.zmx_cylinders` `c.zmx_reimport` `c.zmx_out_of_order` `c.zmx_plate_export` `c.zmx_virtual_stop` `c.zmx_thickness_solves` `c.zmx_insert` `c.optiland_json` | `.raycrafter` project files, ZMX import (with fold and curved mirrors unfolded, a galvo's angles as fields, scanning mirrors part way along the path as configurations, a tilted flat plate tilted) and export (with them folded) |
| `optomech.md` | `raycrafter.optomech.*` `scripts/make_optomech.py` `scripts/optomech_check.py` `c.cage_cubes` `c.cage_cube_drawing` | cage cubes the light passes through (#450): their parts made from vendor STEP files, channels that clip the light, cuts and meshes for drawing |
| `cad.md` | `c.step_export` `c.step_kernel` | STEP files for CAD tools, the optional CAD library |
| `gui.md` | `g.polarisation_parts_browser` `g.specs_table` `g.*` `raycrafter.palette` `raycrafter.__main__` | anything in the window |
| `report3d.md` | `r.*` `c.box_shells` `c.scene` `c.scene_camera` `c.plot_geometry` `c.element_drawing` `c.mirror_tags` `c.scan_view` `c.scanned_light` `c.svg_export` `r.svg_figures` `c.fold_path` `c.folded_drawing` `c.cube_ways` `c.focus_guides` `c.phantom_layout` | HTML report, live report, 3D scene, SVG export of the bench and the plots, drawing geometry shared by GUI and report, the side view drawn folded, the focus guides on the side view (#495) |
| `scripting.md` | `ct.polarisation_part_tools` `raycrafter.polarisation_part_methods` `raycrafter.api` `raycrafter.*_methods` `raycrafter.design_files` `raycrafter.material_info` `raycrafter.__init__` `raycrafter.worker_process` `raycrafter.claude_connect` `raycrafter.codex_connect` `ct.*` `m.*` | Python `Bench`, MCP tools, agent link to the open window |
| `lessons.md` | `raycrafter.lessons.*` `scripts/make_lesson_pages.py` `scripts/make_rayman_pictures.py` | guided lessons: their format, checks, pictures, pages and the player |
| `dev.md` | `raycrafter._version` `raycrafter.updates` `raycrafter.shortcuts` `pyproject.toml` CI `tests/` layout, `scripts/` (other) | tooling, tests, CI, releases, OL upgrades, "Test in Zemax" checks |

`tests/test_unit/test_<topic-ish>.py` and `tests/test_integration/gui/test_<area>.py`: each topic
file lists its own tests.

## Typical tasks: which topics to read

| Task | Read |
|---|---|
| New bench edit (e.g. a new lock rule) | bench, return_pass (its table of edits), then scripting (Bench/MCP wrappers), gui (menu/tool) |
| New instrument kind (Instruments menu, #377) | bench ("How to add an instrument kind"), then optics |
| New bench component or design setting | the checklist below, then bench, files, gui, scripting, report3d |
| New analysis or metric | analyses, optics, then gui (panel), report3d (figure), scripting |
| Tolerancing | tolerancing, then analyses (wavefront), bench (`c.tolerance_set`) |
| Detector light, tissue phantom, scattering | collection, then bench (`c.phantom_settings`), optics |
| New field property | the checklist below, then optics, bench, files, gui, scripting, report3d |
| GUI-only change | gui |
| Splash, icons, logo, colours, fonts | `branding.md` alone |
| New MCP tool / Bench method | scripting, plus the topic that owns the logic |
| File format change | files, bench |
| STEP export, anything CAD | cad, then scripting, gui |
| Cage cubes (optomech parts) | optomech, then bench, optics, gui |
| New lesson, or the lesson format | lessons, then scripting (`Bench`, which steps use) |
| Release / OL upgrade | dev; for a release, also releasing.md |

## Checklist: adding something to a design

For a new OS field, bench component or field property, go through every step; grep the names.
What is left unsupported and matters gets a `known problem` issue (CLAUDE.md).

1. State (bench.md): the field or dataclass in `c.state`; `state_from_dict` (a nested dataclass
   or enum needs code there; `state_to_dict` needs none); `OS.optics_alone` (leave out
   what changes no optics). Undo needs nothing (`UndoHistory` copies the whole OS).
2. Rules: a function in a `c.<topic>` module; a one-line OM wrapper, guarded (`c.model_guards`), with its
   entry in `return_pass_edits._HANDLERS`; for a new element or property, how light coming
   back meets it (`return_pass.mirrored`, `element_problem`).
3. Project file (files.md): `DESIGN_KEYS`, `_design_to_dict`, `_design_from_dict`; an element
   also `element_to_dict` / `element_from_dict` (shared with `c.user_parts`); a new
   key needs a line in `ADDED_DESIGN_KEYS`, not a new `FORMAT_VERSION` (files.md Rules).
4. ZMX: `c.zmx_export.save_zmx` and `c.zmx_import.load_zmx`.
5. Optics and analyses: `build_optic`, `launch_rays`, `trace_fast`; time the fast path.
6. Window (gui.md): `Tool`, `TOOL_DETAILS`, `tool_icons`, `ToolActions.choose_tool`, a
   `ContextBar` page; `SideView.update_view`, `axis_ranges`; `MW.is_dragging`,
   `recompute_and_redraw` / `update_slow_plots`, `show_new_design` (after undo, open);
   `BenchViewer`.
7. Scripts and agents (scripting.md): `get_design`, `_element_properties` or
   `field_properties` + `FIELD_PROPERTY_NAMES`; the tool name lists; a `Bench` mixin;
   `ElementInfo` / `FieldInfo` via `_element_info` / `_field_info`.
8. Report and 3D (report3d.md): `draw_ray_diagram`, `build_report_html` + `EXPLANATIONS`,
   `build_scene` (a new object kind: `g.view_3d.LINE_WIDTH_PX`); a new plot: `PLOT_KINDS`,
   `draw_named_plot`, the `get_plot` docstring in `m.server`.

Assumptions to check:
- Is every element a lens? `OS.elements` vs `OS.lenses` / `isinstance(e, PlacedLens)`; what focuses
  is `OS.focusing_elements` (lenses and curved mirrors); a flat mirror is `is_fold_mirror`;
  `first_lens_z` vs `first_surface_z`; `surface_range` (an element may have no surface).
- Front-of-bench rules: `source_plane_problem`, `keep_source_gap`, `free_front_z`, used by
  `c.moving` `c.assemblies` `c.plossl` `c.replacement`.
- Air everywhere? A gap may hold a medium (`c.media`): `OS.medium_behind`,
  `medium_at_source` (a thin lens right on the SP is behind it: `is_in_front_of_source`), `image_medium`; an object point's NA is n sin(theta).
- Beams or object points (`OS.has_finite_object`)? One fld or all? Colours only through
  `field_colours` (never `field.colour`).

## Shared conventions (the contract between topics)

- Lengths mm; z along the optical axis from the start of the axis; light travels to +z; y up.
- Angles degrees; vergence dioptres (1/m, + converging); wavelengths nm (OL wants um).
- Elements (lenses, apertures, mirrors and obstructions together, `OS.elements`) numbered from 0 left to right; flds
  from 0 in creation order; gaps by the index of the element in front (SP gap:
  `c.gaps.SOURCE_GAP_INDEX`).
- All editing rules are functions of an OS in a `c.<topic>` module; OM methods are one-line
  wrappers (CLAUDE.md "The model is a thin front"). A refused edit raises `ValueError` with a
  user-readable reason; front ends show it.
- `c` never imports Qt. Nothing outside `g` imports `g` (except `__main__`).

## Dependency direction (verified 261128)

`c.prescription` <- `c.state` <- everything else in `c`. `c.optic_builder` builds the OL `Optic`
from an OS; `c.analysis` traces it; `r` and `g` draw results; `raycrafter.api` and `ct` drive OM
(`m` publishes `ct` over MCP).
`c.model` imports `l` (catalogue). OS is the hub: changing it touches files (project format),
history (snapshots, free), scripting (`state_to_dict`), and gui.

## Hot files (conflict risk in parallel work)

Commits touching them, of the 92 to 261128: `g.main_window` 32, `c.model` 27, `g.side_view` 22,
`ct.tools` 19, `c.state` 12, `raycrafter.api` 12, `palette` 11. Most edits there are additive
(a wrapper, a menu entry, a tool). Changing OS fields or the MW update path needs Rob's agreement
before parallel work starts.

## Maintaining these docs

- Maps are routing, not documentation: one line per module. Module docstrings hold the detail;
  never copy them here.
- Point to code by module, class or function name, which can be grepped. No line numbers or
  line counts: they go stale. Renaming or removing a named function -> grep `agent_docs/`.
- Each topic file is the map and rules, read for every task in its area. Its decision log is
  `log/<topic>.md`: read it only before changing or reversing a decision.
- Update the topic file in the same commit as the code: map, rules, and a log entry (in
  `log/<topic>.md`) if a decision was made. New module -> add it to exactly one topic table above and that topic's map;
  `tests/test_unit/test_agent_docs.py` fails until you do. It also fails on a backticked name
  or file that is no longer in the code (logs excepted).
- Log entries: newest last, <= ~5 lines: `### YYMMDD Title (#N)` then `D:` / `W:`, `N:` for a
  later note. The log states the current decisions only: a reversed or changed decision edits
  or removes the old entry in the same commit (an old choice worth knowing goes in `W:` as
  rejected); a removed feature's entries go. No `X:` lines in new entries. A decision spanning
  topics: log it in the main one, one-line pointer in the others.
- Ask Rob before logging a decision he has not made or agreed to.
- Full original decision log (human prose, to 261126): `git show 3722753:log.md`.

## Parallel work

One worktree (folder) per agent, each on its own feature branch from `dev`, outside Dropbox,
with its own venv. Details for humans: `AGENT_WORKFLOW.md`. Before starting, check the hot files
above and agree any OS change with Rob.

Implementation sub-agents default to Sonnet; Opus is for orchestration, review and physics.
Brief Sonnet explicitly: name the files and functions, the exact behaviour wanted and the tests;
leave it no design choices it could make differently from you.

A brief to a sub-agent says, in a few lines each:
- Goal and done-when; the issue number.
- Files it may change (others: ask); any interface already agreed.
- Topic files to read (by name), and the facts already found, so it need not rediscover them.
- Tests to run; what not to do (push, touch `main`, other repos).
- Report: files changed, decisions made, test results, anything left or unsure.
