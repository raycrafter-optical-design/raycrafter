# scripting: the Python Bench, the MCP server and the agent link

## Scope
`raycrafter.api` `raycrafter.aberrated_lens_methods` `raycrafter.analysis_methods` `raycrafter.aperture_methods` `raycrafter.assembly_methods`
`raycrafter.detector_methods` `raycrafter.phantom_methods` `raycrafter.fold_mirror_methods` `raycrafter.sweep_methods` `raycrafter.collimation_methods` `raycrafter.named_design_methods` `raycrafter.stop_methods` `raycrafter.plane_methods` `raycrafter.field_methods` `raycrafter.gap_methods` `raycrafter.glass_methods` `raycrafter.wavefront_methods` `raycrafter.polychromatic_methods` `raycrafter.image_methods` `raycrafter.label_methods` `raycrafter.window_methods` `raycrafter.medium_methods` `raycrafter.tolerance_methods` `raycrafter.material_info`
`raycrafter.design_files` `raycrafter.__init__` `raycrafter.worker_process` `raycrafter.claude_connect` `ct.*` `m.*`. Window end of the link: `g.agent_link`
(gui.md).
Tests: unit `test_api` `test_mcp_tools` `test_mcp_server` `test_agent_link` `test_fold_mirror_api` `test_windows_media_api` `test_tolerance_tools` `test_tolerance_jobs` `test_tolerance_report_view` `test_summary_evaluation_plane` `test_claude_connect`;
integration `test_tool_process`; gui `test_window` (agent edits the open window) and
`test_agent_activity`. `test_api` runs the docstring examples of `Bench`, every `*_methods` mixin,
`design_files` and `l.selection`.

## Map
- `raycrafter.api`: `Bench` (+ `ElementInfo` `FieldInfo` `DesignSummary`). `Bench()` headless;
  `Bench.connect()` drives the open window. Edits go through `DesignTools`; analyses run locally
  on a copy and return NumPy results (`_call`, `_state`). HOT.
- `*_methods.py`, `design_files.py`: `Bench` mixins (`analysis_methods`, `aperture_methods`, `fold_mirror_methods`, assemblies/user parts,
  flds, gaps/SP, detector, stop, planes, sweeps, files incl. `reimport_original_zmx`, tool of the same name), split out to keep `api.py` under 1000 lines.
- `raycrafter.__init__`: lazy `Bench` import so `import raycrafter` doesn't load OL/matplotlib.
- `ct.tools`: `DesignTools`: every agent operation as plain methods on an OM; no MCP library.
  HOT.
- `ct.detector_tools`: `DesignTools` mixin: get, set and remove the detector.
- `ct.aberrated_lens_tools` (#323): `DesignTools` mixin: `add_aberrated_lens`, `set_lens_aberrations`
  (terms in waves at `wavelength_nm`, default the selected field's; null keeps; `remove`);
  `aberration_properties` gives `get_design` each element's `aberrations` (um, waves, Petzval, S1-S5).
  `fill` (default False for both: only the lens changes) fits the beams to the lens
  (`c.aberrated_lens_fit`, optics.md; "Fill this lens"); the reply has `filled`.
  Bench side: `raycrafter.aberrated_lens_methods` (`ElementInfo.aberrations`: full field and um).
- `ct.label_tools`: `DesignTools` mixin: `set_label`, `rename_assembly` (#109). Bench side:
  `raycrafter.label_methods`. `get_design` gives every element's `name` and `label`.
- `ct.window_tools`: `DesignTools` mixin: `add_window`, `set_window` (None keeps a setting),
  `list_window_options` (#189); `window_properties` gives `get_design` each lens's `is_window` /
  `window`. Bench side: `raycrafter.window_methods` (`ElementInfo.is_window`, `window_material`,
  `window_coating`; size is `clear_diameter_mm` / `thickness_mm`). A window stays `type` "lens".
- Black box (#266): a Whitebox part is a lens (`type` "lens", vendor "Whitebox") with
  `ElementInfo.is_black_box` / `get_design`'s `is_black_box` true (#278; the bench list says "black box" and, for a box with a vendor stop, "input stop Ø20 mm": `input_stop_diameter_mm`, #294; `reversed` and `facing`: which way round, #299); its refusals
  (beam wavelength, media beside it, Plossl) are the core's `ValueError`s. Rays outside its
  fit: `get_summary`'s and `DesignSummary`'s `warnings` (`c.black_box_notes.black_box_warnings`),
  which also name an immersion objective whose front's gap lacks its medium (`c.immersion`).
- `ct.medium_tools`: `DesignTools` mixin: `set_gap_medium` (the gap behind an element; behind the
  last one the image gap), `set_source_medium`, `list_media` (#189). `get_design` gives each
  element's `medium_after`, `source.medium` and `image_medium` (`medium_properties`). Bench side:
  `raycrafter.medium_methods` (also `source_medium`, `image_medium`, `medium_label`;
  `ElementInfo.medium_after`). `raycrafter.material_info`: `MaterialInfo` for the lists.
  A material or medium is a name, a label, or a custom model glass from `refractive_index` +
  `abbe_number` (+ `line` d or e): `c.materials.resolve_material` does that, `c.windows.named_coating`
  the coating; the tools only pass the arguments.
- `ct.stop_tools`: `DesignTools` mixin: get and set the aperture stop; make the flds fill it.
- `ct.fold_mirror_tools`: `DesignTools` mixin: `add_mirror`, `insert_mirror`, `set_mirror` (fold
  mirrors, `c.fold_mirrors`), `get_position_in_space` (`c.fold_path`). Bench side:
  `raycrafter.fold_mirror_methods` (`add_mirror` also takes a `z_mm`, `insert_mirror`,
  `set_mirror`, `position_in_space`).
- `ct.mirror_tools`: the scan mirror, not a fold mirror. `DesignTools` mixin: `set_scan_mirror`, `set_light_guide` (#330; `get_design["light_guide"]`, `Bench.light_guide`), `set_beam_profile` (also its `fill_factor`; Bench side:
  `field_methods`). The colour rule (#284, optics.md): `get_design` and `Bench.colour_rule_automatic` say if
  it follows the fields; `set_colour_rule("auto")` turns that on. `set_field_wavelengths([nm, ...])` (Bench and MCP, #137) crosses every
  angle with every wavelength (`ct.tools` `DesignTools`, `field_methods`).
- EP (#245): `ct.plane_tools` `set_evaluation_plane` (z, or none: where it last was),
  `couple_evaluation_plane`, `move_evaluation_plane_to_nearest_focus`; `get_design`'s
  `evaluation_plane` (`separate`, `z_mm` in use, `chosen_z_mm`; `evaluation_plane_properties`). Bench:
  `raycrafter.plane_methods` `evaluation_plane` (property: z or None; set None to couple),
  `separate_evaluation_plane`, `move_evaluation_plane_to_nearest_focus`. Bench's follow analyses take
  `Bench._evaluated` (= `evaluated_state(_state)`); `summary`'s spot sizes, Airy radii and chief rays follow
  it too (`DesignSummary.evaluation_plane_z_mm` says so, None while coupled; `get_summary` likewise), its
  first-order values and f-number stay on `_state`; teaching overlays, collimation, glass,
  back aperture and footprint diagram stay on `_state`. `plot` follows through `draw_named_plot`.
- `ct.tools` `put_source_on_focus` (#279; `Bench.put_source_on_focus` in `gap_methods`, returns the SP's z): SP onto
  the first lens's F (`c.focal_links.put_source_on_focus`). `autofocus`'s refusal may be a
  `c.focusing.SourceOffFocusError` (still a `ValueError`; over the link it arrives as one).
- `ct.plane_tools`: `DesignTools` mixin: `get_key_planes`, `move_element_to`,
  `set_image_radius` (0 = flat; one radius = bowl, or tangential + sagittal; `get_design` has
  `image_tangential_radius_mm` / `image_sagittal_radius_mm`, null when flat), `set_image_semi_aperture`
  (0 = none; `get_design` has `image_semi_aperture_mm`; `Bench.set_image_semi_aperture`). A beam's
  vignetting factors are in `get_design`'s fields and `get_ray_fan` has `sagittal_pupil_position`.
- `ct.analysis_tools`: `DesignTools` mixin: the curve getters (MTF, ray fan, through-focus,
  field curvature, distortion); `json_number`; `not_for_light_guide(kind)`, the decorator by
  which every getter of an analysis of one fld answers only `{"note": LIGHT_GUIDE_REASON}`
  with a light guide (#331). `get_summary` then gives `core_image` and no `spots`. `Bench`'s
  own analysis methods (`*_methods`, which call `c` directly) do not follow it yet.
- `ct.named_design_tools`: `DesignTools` mixin: `list_designs`, `save_design`, `choose_design`,
  `edit_design`, `remove_design`, `compare_designs`; link-only `get_named_design_states` (for
  `Bench.write_comparison`).
- `ct.collimation_tools`: `DesignTools` mixin: `get_collimation`.
- `ct.glass_tools`: `DesignTools` mixin: `get_transmission`, `get_light_delivered` (#301, `c.collection`),
  `get_dispersion`. Bench side: `raycrafter.glass_methods` (`transmission`, `light_delivered`, `dispersion` and
  their spectra; local, on a copy).
- `ct.image_tools`: `DesignTools` mixin: `get_image_simulation` (returns a PNG; `m.server`
  wraps it as an image). Bench side: `raycrafter.image_methods`.
- `ct.polychromatic_tools`: `DesignTools` mixin: `get_polychromatic_spot`,
  `get_polychromatic_mtf`, `get_focal_shift`. Bench side: `raycrafter.polychromatic_methods`.
- `ct.tolerance_tools` (#252): `DesignTools` mixin: `get_tolerances`, `set_tolerances` and
  `set_element_tolerances` (editing: the saved set), `run_tolerance_analysis` (any input changed
  for one run, `c.tolerances.with_tolerances`; `c.tolerance_advice.result_and_advice`, every
  build's values only with `include_builds`), `evaluate_errors` (what-if, element keys as text,
  `c.perturbation.errors_from_plain`), `write_tolerance_report`. The last three are background
  tools, with `ct.link.EXTRA_TIMEOUTS_S` for the long ones; `OWN_WORKER_TOOL_NAMES` (the
  analysis, the report) run in a worker of their own (`g.agent_link.AgentLink.process_for`), so
  other background tools are not kept waiting. Bench side:
  `raycrafter.tolerance_methods` (`tolerances`, `set_tolerances`, `set_element_tolerances`,
  `tolerance_analysis` -> `ToleranceResult`, `tolerance_advice`, `what_if`,
  `write_tolerance_report`; analyses run locally on `_state()`).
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
- The open tolerance report (#295): `ct.tolerance_report_view` (`OpenToleranceReport`, `ReportSnapshot`,
  `describe_open_report`, `without_builds`, `design_changes`) and `get_open_tolerance_report(include_builds)`
  (`ToleranceTools`; read-only, instant, not background; `Bench.open_tolerance_report`). The answer is
  `report_open`, `stale` / `stale_reason` / `changed` and `result`, which is exactly `run_tolerance_analysis`'s dict
  (settings are `result["tolerance_set"]`; `without_builds` is the one place `per_build` is dropped, also for
  `tolerance_result`). The tool asks `DesignTools.report_source` (a callable giving a `ReportSnapshot`) what the front end
  holds, and compares that report's design with `state_to_dict(model.state)` now: stale if a key in `_CHANGE_WORDS`
  differs (the tolerance set too; not the selected field, rays, labels, colours, element ids: the tolerance set's own entries
  are compared by element position, so reopening the design is no change). Window: `g.tolerance_actions`
  keeps the last finished run's numbers (kept while a newer run is under way, and after one is cancelled or fails; a run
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
- `ct.wavefront_tools`: `DesignTools` mixin: `get_psf`, `get_wavefront_vs_field`, `get_seidel` (#323:
  `compute_seidel(...).to_dict()`: per surface and sums, S1-S5 CL CT mm + W040..W311 waves, `lens_notes`, `note`
  = why none; read-only, in `READ_ONLY_TOOL_NAMES`, which the MCP server publishes). Bench side:
  `raycrafter.wavefront_methods` (`psf`, `wavefront_vs_field`, `seidel` -> `SeidelResult`).
- `ct.sweep_tools`: `DesignTools` mixin: `get_footprint` (the field of view), `get_rms_vs_field`,
  `get_back_aperture`, `set_back_aperture`, `get_footprint_diagram` (any surface, #238). Bench:
  `footprint_diagram`, `footprint_surfaces`.
- `m.server`: publishes `DesignTools` over MCP (`build_server`, `main` = `raycrafter-mcp`).
- `ct.tool_process`: `ToolProcess` (+ `design_snapshot`): the analyses in
  `ct.tools.BACKGROUND_TOOL_NAMES`, called over the link, run on a copy of the window's design in
  a worker process, so the window does not freeze (#127).
- `raycrafter.worker_process`: `WorkerProcess`, `run_worker`: a second Python process fed lines
  of JSON; used by `ct.tool_process`, `r.report_process` and `r.tolerance_process`. A long job may
  send `progress_line`s before its reply (`exchange(on_progress=...)`, #252).
- `ct.link`: localhost HTTP link (`LinkServer` in the window, `LinkClient` in MCP/Bench), port and
  token in `~/.raycrafter/agent_link.json` (`RAYCRAFTER_LINK_FILE` overrides; tests point it
  nowhere).

## Call chain
`Bench` / MCP tool -> `DesignTools` -> (headless: own OM) or (connected: `LinkClient` ->
`g.agent_link` -> window's `DesignTools` on the Qt thread -> window redraws as for a drag).
A background tool instead: Qt thread only takes `design_snapshot` -> `ct.tool_process` worker
(status bar: `g.agent_activity`).

## How to add an operation
OM method first (bench.md) -> `DesignTools` method (docstring = what the agent sees) -> add its
name to `READ_ONLY_TOOL_NAMES` or `EDITING_TOOL_NAMES` in `ct.tools` (editing ones make the
window redraw; `m.server` publishes `TOOL_NAMES`); a read-only one that can take long (more than
about 0.1 s, or growing with a size argument) also to `BACKGROUND_TOOL_NAMES` -> `Bench` method in `api` or a mixin ->
tests in `test_mcp_tools` and `test_api`. Rules stay in `c`; never re-check them here.
New element or fld property (e.g. `angle_x_deg` / `offset_x_mm`, #210, in `set_field`, `FieldInfo`,
`_field_properties`, `_FIELD_PROPERTY_NAMES`; `round_across_beam`, #208, a bool: `set_field_value`'s
`FLAG_ATTRIBUTES`; `Bench.set_field` sends it as a bool): also `_element_properties` / `_field_properties` +
`_FIELD_PROPERTY_NAMES` (`ct.tools`) and `ElementInfo` / `FieldInfo` filled by `_element_info` /
`_field_info` (`api`). New plot: `PLOT_KINDS` (report3d.md); tests draw every kind, so one that
needs something on the bench must be set up in them.

## Rules and pitfalls
- A method that takes an element takes `element: int | str` (index or id, bench.md) and
  resolves it with `DesignTools._element_index`; `Bench` sends it with `plain_reference` and
  returns the snapshot with `Bench.element`. Results report indices (`new_element_index`, ...);
  `get_design` gives each element's `id`. -1 still means the source gap in `optimise_gap`.
- No undo for agents/scripts (Rob's choice). File access unrestricted.
- A background tool runs in another process on a copy: it may read only the bench and the named
  designs (`design_snapshot`), and must change nothing. Editing tools (`optimise_gap`,
  `autofocus`, `save_step`) still run on the Qt thread.
- Requests that make no sense raise `ValueError` with an explanation.
- With fold mirrors every z in `get_design` and `ElementInfo` is along the path (the design stays
  straight); only `get_position_in_space` / `Bench.position_in_space` gives space. A tool that
  edits settings takes them as explicit keyword parameters, None = leave as it is (not
  `**kwargs`: docstrings and MCP schemas need the names). The MCP SDK ignores an unknown
  argument name, so a misspelt one does nothing; `Bench` raises `TypeError`.
- `ElementInfo` fields only a mirror has (`incidence_deg` ... `length_mm`) are None for other
  elements; `get_design` gives a mirror's keys by `_element_properties` and a top-level `folded`.
- Only `m.server` imports the `mcp` library; `ct` works without the extra and never imports `m`.
- `m.server` must print nothing to stdout (it is the MCP channel).

## Log
### 261206 Agents can read the open tolerance report (#295)
D: `get_open_tolerance_report` (MCP, link, `Bench.open_tolerance_report`): the last finished run's numbers in the format of
`run_tolerance_analysis`, with `stale` and why if the design or its tolerance set changed since; "no report" otherwise. Window:
the run's result is kept by `ToleranceActions`; no window: the latest background job's. Rob: "The AI tools should be able to read
an open tolerance report so that they can discuss it and plan things interactively with the user."
W: the report page is a browser file the window cannot read back, and the result was thrown away after writing it; keeping
the dict (not recomputing) makes the tool instant and gives one format with `tolerance_result`. With several windows the
link's (newest) one answers; only the newest run per window is kept.
N: 261206 review: the window keeps the last finished report while a newer run is under way or after it is cancelled
(its page stays open too); element ids and field colours are no change. A report reopened from a file cannot be read.
### 261206 Long tolerance analyses are background jobs in the MCP server (#256)
D: start/poll/result/cancel tools, jobs in the MCP server process with a worker each, design
copied at the start. The synchronous tool stays for short runs.
W: a longer link timeout cannot help, the client gives up first; progress notifications would need
the client to reset its timer on them (not all do) and block the one tool call anyway.
### 261124 MCP server uses the official `mcp` SDK, in its own package (#26)
D: `m` built on the official `mcp` SDK (`MCPServer`), pinned to a minor version, `mcp` extra.
`DesignTools` holds tools as plain methods on an OM; `server.py` only publishes them. File load
and save unrestricted; no undo/redo (Rob's choice).
W: `fastmcp` a bigger dependency we don't need. Tools free of the MCP library can drive the GUI's
model too. Not named `mcp` to avoid confusion with the library.

### 261124 Agents reach the open window through a local HTTP link (#28)
D: GUI runs a localhost-only stdlib HTTP server; port and random token in
`~/.raycrafter/agent_link.json` (mode 600). `raycrafter-mcp` tries the window on every call and
falls back to its own headless model; results say which (`connected_to`). Calls run on the Qt
thread via a signal. On by default; `--no-agent-link` turns it off.
W: the Claude app starts the MCP server itself over stdio (a separate process). Window hosting
MCP over HTTP rejected: the app launches local servers, not connects. Fallback keeps the server
useful with no window.

### 261201 The agent tools and the window link are `raycrafter.control` (#33)
D: `DesignTools`, its mixins and the link moved out of `m`, which holds only the MCP server. No
aliases for the old import paths. Rob agreed.
W: `Bench` and the window use them too. The name "remote" rejected: a headless `Bench` is local.
X: 261124 "MCP server uses the official `mcp` SDK, in its own package" (where the tools live).

### 261202 Slow agent analyses run in a worker process (#127)
D: link calls in `BACKGROUND_TOOL_NAMES` run on a copy of the design in a separate process
(`ct.tool_process`); the status bar says so; given up after 100 s. Rob agreed.
W: a thread stalled redraws by up to 100 ms, and OL has numba parallel code. Capping sizes alone
would still freeze slow machines.

### 261203 Windows and media for scripts and agents (#189)
D: a window stays type "lens" with `is_window` and its window spec; a gap's medium is
`medium_after` of the element in front (the image gap: the last element's), set by
`set_gap_medium` / `set_source_medium`. A material or medium is a name, a label or a custom
index + Abbe number (`c.materials.resolve_material`). Rob agreed.
W: existing tools and `ElementInfo` users keep working; one way to name a gap, as for `set_gap`.

### 261204 Scripts and agents see the evaluation plane through the state (#245)
D: `Bench.evaluation_plane` (z or None) and three tools; analyses follow it in one place per front end
(OM wrappers for `ct`/MCP and the window, `Bench._evaluated`, `draw_named_plot`). The agent link and the
worker processes need nothing: `state_to_dict` carries the two OS fields.
W: Rob's decision 2; a property reads as in the issue (`Bench.evaluation_plane`, get / set / couple).

### 261206 The summary's spot and chief ray follow the evaluation plane (#282)
D: `Bench.summary` and `get_summary` take RMS, Airy radius and chief ray from `evaluated_state`, as `spots()` does;
EFL, BFL, magnification (Optiland's, independent of the image plane: tested), f-number and `image_z_mm` stay the
whole design's. New `DesignSummary.evaluation_plane_z_mm` (and `get_summary["evaluation_plane_z_mm"]`): None while
coupled, when every value is the old trace's (one trace, as before). `MIN_IMAGE_GAP_MM` is unchanged (Rob).
W: the chief ray read 0.65 mm behind the EP on the Cousa-like case (water 0.35 mm behind a coverslip), 1.9 um off
Zemax. Rob approved. Not changed (own issue): the window's status bar and the HTML report's chips stay at the IP.

### 261209 Help > Connect to Claude
D: `raycrafter.claude_connect` (Qt-free) builds the lines to paste for this install (`raycrafter-mcp` beside `sys.executable`, or `uvx` for a uvx run) and a local HTML page with copy buttons; Help always offers it. It only reads Claude desktop's and Claude Code's config files, to say on the page whether each is connected or points at a dead path; the user pastes.
W: the web docs' paste instructions were too hard. Not written to the configs: editing another app's settings unasked. Not hidden once connected (Rob: hiding is dangerous, e.g. connected to one client only).

### 261210 Connect to Claude desktop edits the config (#340)
D: `raycrafter connect-claude-desktop` (dispatched at the top of `gui.app.main`, no Qt) runs `claude_connect.connect_claude_desktop`: adds or corrects only the `raycrafter` entry's `command`/`args`, keeps all else, `.bak` once, refuses a file that is not a JSON object. The page leads with this command; the hand edit is a fallback. Claude Code stays read-only (one `claude mcp add` line).
W: the nested JSON was too easy to break by hand for a first-time user.
X: 261209 Help > Connect to Claude (it only read the config).
