# RayCrafter: instructions for coding agents (and humans)

RayCrafter is a lens-level optical design tool: users place off-the-shelf lenses on an optical
axis and see spots, MTF, aberrations and so on update live. Optiland does the optics. The code
is written mainly by coding agents, but it must be readable and maintainable by people who use
little or no AI. If something would confuse a careful human reader, it is wrong.


# Architecture rules

- **`raycrafter.core` never imports Qt.** It holds the optical model and the analyses. The GUI,
  the HTML report, scripts and the MCP server for AI agents all use the same core API.
- **Model/view.** The GUI (`raycrafter.gui`) displays the core model and turns user actions into
  calls on it. It holds no optical state of its own beyond what it needs to draw.
- **Object-oriented, modular.** One clear responsibility per module. Subpackages must be usable
  on their own, e.g. `from raycrafter.lenscatalog import thorlabs` must not pull in Qt or the GUI.
- **Responsiveness first.** The GUI must respond immediately, on slow machines too (Optiland
  is noticeably slower on some). Be very careful about what is calculated on every change
  (each drag event or slider tick): only what the user is watching while they drag. Anything
  else goes on the slow path (after changes settle) or runs only once nothing is being
  dragged, as the f-number does (`MainWindow.is_dragging`). Measure what you add to the fast
  path; the side view shows the trace and draw times (View > Show timings).
- **The model is a thin front.** `OpticalModel` (`core/model.py`) holds only what needs more
  than the bench state: the catalogue, the user parts folder, undo and files. Any editing rule
  or calculation goes in a topic module of `core` as a function of an `OpticalState`
  (`placement`, `moving`, `gaps`, `assemblies`, `replacement`, `gap_optimisation`, ...), or in
  a new module. The model method is then a one-line wrapper whose docstring says what it does
  in one line and names that function; the details are documented there, not repeated.
- **File size.** Aim for files under about 1000 lines. This is a soft limit: if a file has to be
  bigger, say why in its topic's log in `agent_docs/`.
- **Optiland.** It is pinned to the exact version we have tested against in `pyproject.toml`
  (`optiland==x.y.z`, never a range). Any workaround for an
  Optiland bug goes in one clearly marked place, with a comment that links to the upstream issue.
  Delete the workaround once the fix is released. When new versions of Optiland are released:
  test them and upgrade as soon as possible. Every workaround, and every upstream fix we are
  waiting for, is recorded in `optiland_fix.md` (see Releases for the check at each release).
- **Rob always files reports upstream** (Optiland or any other project: issues, pull requests
  and comments). Agents search for existing reports and draft the text, but never post it.
  The draft goes in an issue in the `evaluation` repo labelled `Upstream`, never in a local
  file: what goes wrong, a minimal verified reproduction, the versions checked, our patch
  and why, and the proposed upstream text (a new issue, a comment on an existing one, or a
  PR). Follow the format of the earlier `Upstream` issues there.
- If we find an issue in Optiland (or other upstreams) that has a fairly easy clear fix, you
  may flag it as such and suggest we file a PR. Do not act on this until a plan is confirmed.

Package layout:

```
raycrafter/
  core/          Qt-free model, building the Optiland system, analyses
  lenscatalog/   lens catalogues (JSON data plus loaders)
  report/        HTML report (matplotlib figures)
  gui/           PyQt6 + pyqtgraph application
  control/       the operations agents and scripts perform, and the link to the open window
  mcp_server/    publishes those operations to AI agents over MCP
  api.py         the Python scripting interface, ``Bench`` (with the ``*_methods.py`` mixins)
  palette.py     colours shared by the GUI and the report
```


# Code style

- Use descriptive variable names; avoid abbreviations that a newcomer would have to guess.
- Use white space well, including blank lines between functions and between logical blocks.
- Aim for lines of at most 100 chars. Up to 120 is allowed where it helps readability.
  `ruff format` wraps at 100 and the linter complains only above 120.
- Every public module, class and function gets a docstring in the NumPy style. Keep it short
  for simple functions.
- Add type hints to public functions and methods.
- Where the intent of a piece of code is not obvious (physics, Qt quirks, Optiland workarounds),
  explain it in a comment.
- Physical units go in names or comments (`_mm`, `_um`, degrees, dioptres).
- Once a feature is complete, remove any dead code.


# GUI conventions

- **Visual design.** Before modifying the GUI or building a new element, panel or window,
  read `visual_design_templates.md`: how controls, spacing, colours and tables should look.
  Otherwise there is no need to read it.
- **Every drop-down**, anywhere in RayCrafter, lists its entries in one consistent order, whatever
  is selected. Always make one with `CurrentFirstComboBox` (`gui/current_first_combo.py`; the
  name is historical), never a plain `QComboBox` (a test checks this).
- **A control appearing or disappearing moves nothing else.** Showing or hiding a control (a
  box that applies to only one setting, a note, a button) must not shift or resize the controls
  that stay. Give the control its room from the start, so that it just pops in and out: the
  layout keeps its space while it is hidden (`setRetainSizeWhenHidden`, as `_keep_room` in
  `gui/field_editor.py`), or the room is a row or column of its own. A test that shows and hides
  it and compares the other widgets' geometry is welcome.
- **Tooltips are brief labels**: a few words that name the control or what it does ("Close",
  "Field angle at which H = 1"), never sentences or paragraphs of information. Explanation
  (conditions, caveats, how something is worked out) goes in the user docs, with at most one
  short line in the window itself.


# Tests

- Run a few files with `uv run pytest <files>`; the whole suite with `uv run pytest -n auto`
  (in parallel, about 4 minutes; one process takes about 13). Coverage is off unless asked
  for (`--cov=raycrafter`); CI measures it. Tests live in `tests/test_unit` (fast, no display) and
  `tests/test_integration` (GUI, packaging, slower). GUI tests run headless.
- Every change to the optics must keep the physics checks passing (e.g. the ACT508-200-A back
  focal length). A new analysis needs at least one check against a known value.
- A bug fix comes with a test that would have caught the bug.
- **Edge cases are checked against Zemax.** When we fix a problem where RayCrafter went wrong in
  an edge case (e.g. #129 and #193, a heavily stopped-down beam), we want to know that the
  solution matches Zemax, and that it has not drifted since. Model the case as a `.raycrafter`
  bench in the `evaluation` repo (`designs/from_raycrafter/`, beside the other designs compared
  with Zemax; its README says how to add one), with a comparison that runs the fixed operation
  again. These are our integration tests against Zemax: public, and clear about what works and
  what does not. They should be re-run every so often: every release eventually, but for now
  every two or three releases. **Rob initiates these runs**; agents prepare the designs and, when
  a release is being prepared, ask whether one is due.
- **Checks that need Zemax.** The `evaluation` repo is the ground truth for them: each check is a
  design there (`designs/from_raycrafter/`) that Zemax is run on by script
  (`make_zemax_reference.py`; its `RUN_ZEMAX.md` says how). Nothing is read, set or saved by hand
  in OpticStudio: if a check needs a step the script lacks, add it to the script. Rob runs it:
  label the issue `Test in Zemax` (Rob finds his work by that label), and say in the issue which
  designs to run, the numbers expected and what counts as a pass.


# Workflow

- **Branches.** Commit straight to the long-lived `dev` branch; only Rob merges `dev` into
  `main`. Use a feature branch only for big or risky changes, work that may
  be thrown away, code written in parallel with another agent's, or when Rob asks for one. Docs and small fixes never need one: if the checkout is in use
  by another session, make a detached worktree (`git worktree add --detach <path> origin/dev`),
  commit there and `git push origin HEAD:dev`. Push a feature branch to GitHub only when a pull
  request or a person needs it. Whoever merges a branch deletes it in the same step, locally and
  on GitHub, with its worktree and venv. Pull requests (from forks or feature branches) target
  `dev`, never `main`.
- **CI** runs on pushes to `main`, on every pull request, on tags, and by hand from the
  Actions tab. Pushes to `dev` or feature branches are not tested by CI, so the local checks
  below are what stand between them and `main`.
- Use GitHub issues for substantial bugs, features and design questions, so there is a public
  record of what was done and why. Reference the issue in commits and PRs.
- **Known problems.** For now, while the project is young, a feature is done when it does
  what its issue asks, even if not all of its ramifications are resolved. Each significant
  ramification left unsolved (e.g. something a file format cannot store, or an analysis that
  ignores a new setting) gets its own issue with the `known problem` label. The feature's
  issue is then closed with a comment linking to those known problems. This lets us move
  forward quickly. We will review this choice as the project develops: later we may be
  stricter and keep a feature's issue open until all its ramifications are resolved.
- Before committing, run `uv run pre-commit run --all-files`. Then run the tests for the
  modules you changed (and the topics that use them), not the whole suite. Name in the commit
  message which tests were run.
- **Feature branches off `dev` run only the tests for what they touched**, as commits to `dev`
  do: run them before handing the branch over for review, and again only for what the review
  changes. The full suite runs on the merge into `main` (below).
- **Sub-agents run only the tests for the files they touched**, never the whole suite (a full
  run takes about a quarter of an hour, and a sub-agent tends to repeat it). The session that
  delegated the work runs the whole suite once, before committing it.
- **Delegate large jobs, do small ones yourself** (a soft rule, judged case by case). A
  sub-agent starts with no context: it reads the docs and the code, and its work must be briefed
  and reviewed. That pays off for a large, self-contained job (measuring a batch of parts,
  building a new panel). A small change (a label, moving a control, a few lines in code already
  read) is usually cheaper and faster done directly. Start a separate sub-agent for a new request
  rather than adding it to one that is running.
- **Check at merge time.** When a feature is finished and about to go onto `dev`, the session
  that built it re-reads its own diff for slips while its context is still loaded: a stale doc,
  a missing test, an unhandled case (a medium, a finite object, a mirror, no light). This is a
  quick check, not a review; the release review (`agent_docs/releasing.md`) stays.
- **Offer to commit when a feature is done.** Once a feature works and its tests pass, ask Rob
  whether to commit it (to `dev`, or its feature branch); never end a session with finished work
  left uncommitted without asking. Uncommitted work is easily mistaken for committed, and gets
  mixed up with the next session's changes.
- **Full suite.** `uv run pytest -n auto` runs in full before merging `dev` into `main`, and again
  before a release. A release made straight after that merge does not need a second run.
- Agents may create or comment on issues, push `dev` and feature branches, and open pull
  requests into `dev`.
- Exception: a `/zemax-loop` session (the skill in `2026_RayCrafter/.claude/skills/zemax-loop/`)
  has Rob's standing approval to merge feature branches into `dev`. It still never merges `dev`
  into `main`, tags or releases.
- Stop and ask at natural check-points rather than finishing large pieces of work in one go.
- Expect that people may have changed files you recently worked on or are working on now.
  Re-read a file before modifying it; otherwise you risk reverting a human developer's saved
  changes.
- A change that cannot affect behaviour (a tutorial, colours, docs) needs no test run.


## Releases

Merging `dev` into `main`, tagging and releasing need Rob's explicit approval. When preparing a
release, follow `agent_docs/releasing.md` (Optiland check, adversarial review, release
order, release message and `Changelog.md`).


# Environment

- Use `uv`. The virtual environment lives **outside Dropbox**, because a venv cannot be shared
  between machines or operating systems. On the Mac, run:
  `export UV_PROJECT_ENVIRONMENT=~/uv_venvs/raycrafter_mac` and then `uv sync --extra dev`.
- `uv.lock` is committed so that every developer gets the same environment.
- `rm` and `mv` are aliased to interactive versions on Rob's machines, so use `rm -f` / `mv -f`.


# Agent workflow and `agent_docs/`

`agent_docs/` is a map of the code, split into topics (bench, gui, optics,
...), so an agent can start work without reading the whole code base. It is written tersely,
for agents only; `agent_docs/README.md` defines its abbreviations. `AGENT_WORKFLOW.md` explains
the scheme to humans. For every task:

1. **Orient.** Read `agent_docs/README.md`, then only the topic files its "Typical tasks" table
   names for the task. Read a topic's log only before changing or reversing one of its decisions.
2. **Propose.** Say what you will change and which files you expect to touch (one line is
   enough for a small fix). Changing `OpticalState`, a "hot file" listed in the README, or more
   than one topic needs Rob's agreement before parallel work on those topics.
3. **Read the code you need.** The code is the truth: if a topic file disagrees with it, fix
   the topic file.
4. **Change and test** as usual (tests, pre-commit).
5. **Update the docs in the same commit.** Update the topic's map, "How to add" and "Rules"
   sections if they changed. A new module goes in exactly one topic, in the README's table and
   that topic's map (`tests/test_unit/test_agent_docs.py` checks this). If a decision was made,
   add an entry to the topic's log, `agent_docs/log/<topic>.md`.

The decision log (`agent_docs/log/<topic>.md`) records significant decisions and why, so the
project's history can be traced (e.g. for a paper). Log a decision someone might later ask "why?"
about (architecture, dependencies, tooling, physics approximations, Optiland workarounds,
something tried and abandoned), never routine changes or bug fixes. The log describes the
software as it is now: a reversed decision edits or removes its old entry in the same commit.
Format and details: `agent_docs/README.md` "Maintaining these docs". Ask Rob before logging a
decision he has not made or agreed to.
- **Parallel agents** each work in their own git worktree on their own feature branch from
  `dev`, outside Dropbox, with their own venv (see `AGENT_WORKFLOW.md`).
