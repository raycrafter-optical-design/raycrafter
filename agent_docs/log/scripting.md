# scripting log

Decisions behind `scripting.md` (format: README "Maintaining these docs").

### 261124 MCP server on the official `mcp` SDK; the agent tools in `raycrafter.control` (#26, #33)
D: `m` holds only the MCP server, built on the official `mcp` SDK (`MCPServer`), pinned to a minor
version (a default dependency: dev.md 261209). `DesignTools`, its mixins and the window link are
plain methods on an OM in `ct`, used by `Bench`, the window and `m`. File load and save
unrestricted; no undo/redo (Rob's choice).
W: `fastmcp` a bigger dependency we don't need. "remote" rejected as a name: a headless `Bench`
is local.

### 261124 Agents reach the open window through a local HTTP link (#28)
D: GUI runs a localhost-only stdlib HTTP server; port and random token in
`~/.raycrafter/agent_link.json` (mode 600). `raycrafter-mcp` tries the window on every call and
falls back to its own headless model; results say which (`connected_to`). Calls run on the Qt
thread via a signal. On by default; `--no-agent-link` turns it off.
W: the Claude app starts the MCP server itself over stdio (a separate process). Window hosting
MCP over HTTP rejected: the app launches local servers, not connects. Fallback keeps the server
useful with no window.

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

### 261206 Long tolerance analyses are background jobs in the MCP server (#256)
D: start/poll/result/cancel tools, jobs in the MCP server process with a worker each, design
copied at the start. The synchronous tool stays for short runs.
W: a longer link timeout cannot help, the client gives up first; progress notifications would need
the client to reset its timer on them (not all do) and block the one tool call anyway.

### 261206 The summary's spot and chief ray follow the evaluation plane (#282)
D: `Bench.summary` and `get_summary` take RMS, Airy radius and chief ray from `evaluated_state`, as `spots()` does;
EFL, BFL, magnification (Optiland's, independent of the image plane: tested), f-number and `image_z_mm` stay the
whole design's. New `DesignSummary.evaluation_plane_z_mm` (and `get_summary["evaluation_plane_z_mm"]`): None while
coupled, when every value is the old trace's (one trace, as before). `MIN_IMAGE_GAP_MM` is unchanged (Rob).
W: the chief ray read 0.65 mm behind the EP on the Cousa-like case (water 0.35 mm behind a coverslip), 1.9 um off
Zemax. Rob approved. Not changed (own issue): the window's status bar and the HTML report's chips stay at the IP.

### 261206 Agents can read the open tolerance report (#295)
D: `get_open_tolerance_report` (MCP, link, `Bench.open_tolerance_report`): the last finished run's numbers in the format of
`run_tolerance_analysis`, with `stale` and why if the design or its tolerance set changed since; "no report" otherwise. Window:
the run's result is kept by `ToleranceActions`; no window: the latest background job's. Rob: "The AI tools should be able to read
an open tolerance report so that they can discuss it and plan things interactively with the user."
W: the result was thrown away after writing the page; keeping
the dict (not recomputing) makes the tool instant and gives one format with `tolerance_result`. With several windows the
link's (newest) one answers; only the newest run per window is kept.
N: 261206 review: the window keeps the last finished report while a newer run is under way or after it is cancelled
(its page stays open too); element ids and field colours are no change. A report reopened from a file: tolerancing log, 261222 (#296).

### 261209 Help > Connect to Claude
D: `raycrafter.claude_connect` (Qt-free) builds the lines to paste for this install (`raycrafter-mcp` beside `sys.executable`, or `uvx` for a uvx run) and a local HTML page with copy buttons; Help always offers it. It only reads Claude desktop's and Claude Code's config files, to say on the page whether each is connected or points at a dead path.
W: the web docs' paste instructions were too hard. Not hidden once connected (Rob: hiding is dangerous, e.g. connected to one client only).
Codex (#512): `raycrafter.codex_connect` edits the TOML text itself (no TOML writer dependency, comments survive), checks the result with `tomllib` and refuses what it cannot edit.

### 261210 Connect to Claude desktop edits the config (#340)
D: `raycrafter connect-claude-desktop` (dispatched at the top of `gui.app.main`, no Qt) runs `claude_connect.connect_claude_desktop`: adds or corrects only the `raycrafter` entry's `command`/`args`, keeps all else, `.bak` once, refuses a file that is not a JSON object. The page leads with this command; the hand edit is a fallback. Claude Code stays read-only (one `claude mcp add` line).
W: the nested JSON was too easy to break by hand for a first-time user.

### 261216 File sizes after the obstruction (#374)
N: see log/files.md "Files over the ~1000-line limit that grew with the obstruction".

### 261221 Catalogue scanners for scripts and agents (#451)
D: `list_scanners`, `add_scanner` and `insert_scanner` (agent tools in `ct.scanner_tools`, `Bench` methods in `raycrafter.scanner_methods`), as the issue's Stage 6 brief asked. They are thin: placing is `c.scanner_parts`; a reply lists `new_element_indices` (one per mirror); an unknown part is a `ValueError`, as every refused edit. A scanner's role is no setting (the design's fast axis is chosen by rule, Rob 261220), so `set_mirror_scan` takes none.
N: no tool sets the fast axis yet (`OpticalModel.set_fast_scanner` only); add one when an agent needs the override.

### 261226 A found tube lens is opened as a project file (#593)
D: the tube lens job saves each design as a `.raycrafter` file and `load_project` opens it; no tool takes a design as
data. W: the window's link needs no new design-replacing tool, and the files are what a person keeps.
D: `finish_tube_lens_search` is an agent tool. W: the tolerance analyses take most of the time, and the search's
ranking on paper is already an answer.
D: without `save_folder` the files are in a temporary folder that `TubeLensJobs.close` removes, but for a project written
again since (its time differs from `as_found.json`). W: a window's Save writes to the file it opened, and that work must
outlast the server.

### 261229 Agents read what the user's searches found (#608)
D: `get_open_search_results`, one read-only tool for every search of the window and for several gaps, after `get_open_tolerance_report`. It
gives the result on the screen, or else the newest, and lists the others. W: the user asks about what they see; that may be an older
result, or one brought back from the past searches.
D: `running` and `failed` are lists. W: the search window and "Optimise several gaps" can each run one at the same time.
D: a "better lens" result goes when that form is opened anew for the bench as it is (`SearchWindow.offer`), for the tool as for the
user; it is still among the past searches, and then `stale` says that the bench is another.
D: past searches are listed only with `include_past`. W: up to 50 of them would bury what the user asks about.
D: the tool polls the windows before it answers. W: the timer asks every 0.2 s, and between a search's end and that the answer would be
"100 %, under way".
D: the default answer has two designs in full and the others as the window's list shows them. W: whole, five designs of a relay search
were 37,000 characters and ten would be 48,000 or more, most of it parts, repeated notes and what was searched; an agent mostly needs one design.
D: with no window a job's own `result` is passed on, in brief if it is long. W: the agent knows that form from the `..._result` tool, and a
`SearchReport` is made only by the window's adapters.
