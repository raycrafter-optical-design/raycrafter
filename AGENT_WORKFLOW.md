# How coding agents work on RayCrafter

Most of RayCrafter's code is written by AI coding agents (such as Claude Code), working with the
project's developers. This page explains, for people, the notes the agents keep and how several
agents can work at the same time. The rules the agents themselves follow are in
[CLAUDE.md](CLAUDE.md), under "Agent workflow".


## The problem

Each agent session starts with no memory of earlier ones. Without help, a new session spends
much of its time (and its limited context) re-reading the code to work out how it fits
together. Several agents working at once each pay that cost again, and can make clashing
changes.


## The agent notes: `agent_docs/`

[`agent_docs/`](agent_docs/README.md) holds short notes for agents, one file per topic:

| File | Topic |
|---|---|
| `bench.md` | the bench state and every edit to it (placing, moving, gaps, assemblies, apertures, detector, undo) |
| `optics.md` | building the Optiland system, launching and tracing rays, fields |
| `analyses.md` | spot, through-focus, MTF, ray fan, field curvature, distortion, wavefront, Seidel |
| `tolerancing.md` | tolerance analysis: sensitivity, holder spec, Monte Carlo |
| `collection.md` | light delivered to the detector, tissue phantoms and scattered light |
| `catalog.md` | lens catalogues and user parts |
| `files.md` | project files and Zemax import and export |
| `gui.md` | the window |
| `report3d.md` | the HTML report, the live report and the 3D scene |
| `scripting.md` | the Python `Bench`, the MCP server and the link to the open window |
| `cad.md` | STEP export |
| `lessons.md` | the built-in lessons |
| `dev.md` | tooling, tests, CI, branches, releases |

Each file says which modules and tests the topic owns, gives a one-line map of each module, says
how to extend it and what to watch out for. Each topic's **decision log** (the significant
decisions and why they were made) is a separate file in `agent_docs/log/`, read only when a
decision is about to change, so that routine tasks do not pay for reading it. Every module belongs to exactly one topic; a test
(`tests/test_unit/test_agent_docs.py`) fails if a new module is not added to the notes.

`agent_docs/README.md` is read first. It lists the topics, which ones to read for common tasks,
a checklist for changes that cross topics, the conventions all topics share (units, numbering),
and the files most often changed.

The notes are written tersely, with abbreviations defined in the README (e.g. `OM` for
`OpticalModel`, dates as YYMMDD), because agents read them on every task. They are meant to be
read through an agent; they are not documentation for users. The detail stays in the code's
docstrings, which the notes point to rather than repeat. The decision log used to be a single
`log.md` in plain prose; that version is kept in git (`git show 3722753:log.md`).


## What an agent does for each task

1. Reads `agent_docs/README.md` and only the topic files the task needs.
2. Proposes the change and the files it expects to touch.
3. Reads the code it needs. Where the notes and the code disagree, the code is right and the
   notes are fixed.
4. Makes the change and runs the tests.
5. Updates the topic's notes in the same commit, and adds to its log if a decision was made
   (decisions Rob has not agreed to are asked about first).
6. For substantial work, leaves a short handoff as a comment on the GitHub issue: what was done,
   what was tried and rejected, what is left.


## Working with several agents at once

Each agent needs its own copy of the files, or the agents overwrite each other's edits. Git
provides this with **worktrees**: extra folders, each with its own branch checked out, all
sharing one repository. So each parallel job is one worktree on one branch.

- Work in parallel only on topics that do not overlap. The files that most changes touch
  (`main_window.py`, `model.py`, `side_view.py`, `control/tools.py`, `state.py`) are listed in
  `agent_docs/README.md`; two jobs that both need to change one of them heavily, or that change
  `OpticalState`, should be agreed first or done one after the other.
- **Keep worktrees out of Dropbox**, so that Dropbox does not sync several checkouts to every
  machine. Claude Code's own worktree option may put them inside the repository folder, so make
  them by hand.
- **Give each worktree its own virtual environment.** The editable install in a venv points at
  one checkout, so a shared venv would test another worktree's code.

Starting a job (here called `fields-ui`), from the main checkout:

```
git checkout dev && git pull
git worktree add ~/worktrees/raycrafter-fields-ui -b fields-ui dev
cd ~/worktrees/raycrafter-fields-ui
export UV_PROJECT_ENVIRONMENT=~/uv_venvs/raycrafter_fields-ui
uv sync --extra dev
claude
```

Finishing it, back in the main checkout:

```
git checkout dev
git merge fields-ui          # then run the full tests on the combined code
git worktree remove ~/worktrees/raycrafter-fields-ui
git branch -d fields-ui
rm -rf ~/uv_venvs/raycrafter_fields-ui
```

Someone (Rob, or one agent asked to do so) acts as coordinator: hands out the jobs, agrees any
change to shared interfaces before the work starts, merges the branches into `dev` one at a
time, and runs the tests after each merge.


## Keeping or restarting a session

A session builds up useful understanding, so there is no need to restart one each time a piece
of work is done. Keep it for follow-up fixes, tests and closely related work in the same topic.
Start a fresh session for a different topic, or when a long session starts confusing old and
current code; ask for a handoff on the issue first, so nothing is lost.
