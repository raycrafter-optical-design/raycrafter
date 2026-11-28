# agent_docs: read first

Agent-facing map of RaCr. Terse by design. Humans: see `AGENT_WORKFLOW.md`.
Workflow rules are in `CLAUDE.md` ("Agent workflow"); this file is the index.

## Abbreviations

| Abbr | Means |
|---|---|
| RaCr | RayCrafter |
| OL | Optiland (pinned; see `optiland_fix.md`) |
| `c.` `g.` `r.` `l.` `m.` | `raycrafter.core` `.gui` `.report` `.lenscatalog` `.mcp_server` |
| OM | `c.model.OpticalModel` |
| OS | `c.state.OpticalState` |
| MW / SV | `g.main_window.MainWindow` / `g.side_view.SideView` |
| SP / IP | source plane (`OS.source_z`, where fields are defined) / image plane (`OS.image_z`) |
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
| `optics.md` | `c.optic_builder` `c.ray_launch` `c.fields` `c.field_colours` `c.prescription` | building the OL system, launching rays, fields, glass, wavelengths |
| `analyses.md` | `c.analysis` `c.distortion` | spot, through-focus, MTF, ray fan, field curvature, f-number, distortion; adding an analysis |
| `bench.md` | `c.__init__` `c.state` `c.model` `c.placement` `c.apertures` `c.detector` `c.moving` `c.gaps` `c.assemblies` `c.plossl` `c.replacement` `c.gap_optimisation` `c.history` `c.examples` | any edit to the bench: place, move, gaps, locks, asm, Plossl, replace, optimise gap, undo |
| `catalog.md` | `l.*` `c.user_parts` `scripts/make_thorlabs_catalog.py` | lens catalogue, lens selection, user parts |
| `files.md` | `c.project_file` `c.zmx_import` | `.raycrafter` project files, ZMX import and export |
| `gui.md` | `g.*` `raycrafter.palette` `raycrafter.__main__` | anything in the window |
| `report3d.md` | `r.*` `c.scene` `c.plot_geometry` | HTML report, live report, 3D scene, drawing geometry shared by GUI and report |
| `scripting.md` | `raycrafter.api` `raycrafter.*_methods` `raycrafter.design_files` `raycrafter.__init__` `m.*` | Python `Bench`, MCP tools, agent link to the open window |
| `dev.md` | `pyproject.toml` CI `tests/` layout, `scripts/` (other) | tooling, tests, CI, releases, OL upgrades, "Test in Zemax" checks |

`tests/test_unit/test_<topic-ish>.py` and `tests/test_integration/gui/test_<area>.py`: each topic
file lists its own tests.

## Typical tasks: which topics to read

| Task | Read |
|---|---|
| New bench edit (e.g. a new lock rule) | bench, then scripting (Bench/MCP wrappers), gui (menu/tool) |
| New analysis or metric | analyses, optics, then gui (panel), report3d (figure), scripting |
| New field property | optics, bench (OS), files (format version), gui (field editor) |
| GUI-only change | gui |
| New MCP tool / Bench method | scripting, plus the topic that owns the logic |
| File format change | files, bench |
| Release / OL upgrade | dev |

## Shared conventions (the contract between topics)

- Lengths mm; z along the optical axis from the start of the axis; light travels to +z; y up.
- Angles degrees; vergence dioptres (1/m, + converging); wavelengths nm (OL wants um).
- Lenses numbered from 0 left to right; flds from 0 in creation order; gaps by the index of
  the lens in front (SP gap: `c.gaps.SOURCE_GAP_INDEX`).
- All editing rules are functions of an OS in a `c.<topic>` module; OM methods are one-line
  wrappers (CLAUDE.md "The model is a thin front"). A refused edit raises `ValueError` with a
  user-readable reason; front ends show it.
- `c` never imports Qt. Nothing outside `g` imports `g` (except `__main__`).

## Dependency direction (verified 261128)

`c.prescription` <- `c.state` <- everything else in `c`. `c.optic_builder` builds the OL `Optic`
from an OS; `c.analysis` traces it; `r` and `g` draw results; `raycrafter.api` and `m` drive OM.
`c.model` imports `l` (catalogue). OS is the hub: changing it touches files (project format),
history (snapshots, free), scripting (`state_to_dict`), and gui.

## Hot files (conflict risk in parallel work)

Commits touching them, of the 92 to 261128: `g.main_window` 32, `c.model` 27, `g.side_view` 22,
`m.tools` 19, `c.state` 12, `raycrafter.api` 12, `palette` 11. Most edits there are additive
(a wrapper, a menu entry, a tool). Changing OS fields or the MW update path needs Rob's agreement
before parallel work starts.

## Maintaining these docs

- Maps are routing, not documentation: one line per module. Module docstrings hold the detail;
  never copy them here.
- Update the topic file in the same commit as the code: map, rules, and a log entry if a
  decision was made. New module -> add it to exactly one topic table above and that topic's map;
  `tests/test_unit/test_agent_docs.py` fails until you do.
- Log entries: append only, newest last, <= ~5 lines:
  `### YYMMDD Title (#N)` then `D:` / `W:` / optional `X:` (supersedes, cite date+title),
  `N:` for a later note on an old entry. A decision spanning topics: log it in the main one,
  one-line pointer in the others.
- Ask Rob before logging a decision he has not made or agreed to.
- Full original decision log (human prose, to 261126): `git show 3722753:log.md`.

## Parallel work

One worktree (folder) per agent, each on its own feature branch from `dev`, outside Dropbox,
with its own venv. Details for humans: `AGENT_WORKFLOW.md`. Before starting, check the hot files
above and agree any OS change with Rob.
