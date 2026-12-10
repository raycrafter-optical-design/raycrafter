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
  path; the side view shows the trace and draw times.
- **The model is a thin front.** `OpticalModel` (`core/model.py`) holds only what needs more
  than the bench state: the catalogue, the user parts folder, undo and files. Any editing rule
  or calculation goes in a topic module of `core` as a function of an `OpticalState`
  (`placement`, `moving`, `gaps`, `assemblies`, `replacement`, `gap_optimisation`, ...), or in
  a new module. The model method is then a one-line wrapper whose docstring says what it does
  in one line and names that function; the details are documented there, not repeated.
- **File size.** Aim for files under about 1000 lines. This is a soft limit: if a file has to be
  bigger, say why in its topic's log in `agent_docs/`.
- **Optiland.** It is pinned to a tested minor version in `pyproject.toml`. Any workaround for an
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
- **Every drop-down**, anywhere in RayCrafter, opens with the currently selected entry at the
  top, as the "Beams" drop-down of the field editor does. Otherwise the focus moves
  distractingly when the user returns to the drop-down. Always make one with
  `CurrentFirstComboBox` (`gui/current_first_combo.py`), never a plain `QComboBox` (a test
  checks this), and read or set its choice by data (`currentData`, `findData`), as its rows
  change order.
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

- Run them with `uv run pytest`. Tests live in `tests/test_unit` (fast, no display) and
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
  label the issue `Test in Zemax` (Rob finds his work by that label), add it to the tracking issue
  #176, and say in the issue which designs to run, the numbers expected and what counts as a pass.


# Workflow

- **Branches.** Small, self-contained changes go straight onto `main`. A longer job that
  will take a series of commits is done on the long-lived `dev` branch; once it is complete
  and the local tests pass, `dev` is merged into `main`. Before starting on `dev`, merge
  `main` into it so it has any small fixes made there. A feature branch is used only for
  risky or experimental work: it branches from `dev`, merges back into `dev`, and is then
  deleted. Pull requests (from forks or feature branches) target `dev`, never `main`.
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
- **Full suite.** `uv run pytest` runs in full before merging `dev` into `main`, and again
  before a release. A release made straight after that merge does not need a second run.
- Agents may create or comment on issues, push `dev` and feature branches, and open pull
  requests into `dev`.
- Small changes on `main` may be committed and pushed without asking. Merging `dev` into
  `main`, tagging and releasing need explicit approval from Rob.
- Exception: a `/zemax-loop` session (the skill in `2026_RayCrafter/.claude/skills/zemax-loop/`)
  has Rob's standing approval to merge feature branches into `dev`. It still never merges `dev`
  into `main`, tags or releases.
- Stop and ask at natural check-points rather than finishing large pieces of work in one go.
- Expect that people may have changed files you recently worked on or are working on now.
  Re-read a file before modifying it; otherwise you risk reverting a human developer's saved
  changes.
- If you make changes that are unlikely to affect the codebase, you don't need to run the
  test suite. e.g. you alter a tutorial or change some colours. The full test suite will
  run when merging into dev. Where possible, you can also run only a sub-set of the tests
  following changes.


## Releases

- **Optiland check, before the code review.** When a release is being prepared, first check
  whether Optiland has a new release (`gh release list --repo optiland/optiland`). If it has:
  1. Switch to it (update the pin in `pyproject.toml` and `uv.lock`).
  2. Go through `optiland_fix.md` and remove every workaround the new release makes
     unnecessary. Move its entry to "Retired".
  3. Re-patch anything that is still broken, and make sure each remaining workaround is in
     `optiland_fix.md` with its upstream issue link (if there is none, search existing issues,
     then draft one for Rob to file).
  4. The `evaluation` repo is the place that must hold the ground truth of what patches we
     have applied to temporarily get around Optiland bugs. You should file very detailed
     Issues there associated with those patches explaining what you did and why. Propose if
     we are to file a PR (if the fix is easy) or supply a bug report. You should look at the
     previous bug reports that have been filed by us to see how we are doing them. Label these
     Issues `Upstream`.
  5. Run the full tests and pre-commit hooks.
  Only then start the adversarial code review below. Update the "last checked" date in
  `optiland_fix.md` even when there is no new release.
- When it is time for a new release, you will first conduct an adversarial code review of
  work down between now and the last release. The main tasks of the review will be to find
  bugs that may have been introduced and check that there are no mistakes in the optical
  principles underlying the work. You should also verify that the changes made
  are in keeping with the design plan of the software. Before release you should ensure
  that the agent_docs are all up to date and in sync with the code. Note that agents doing
  the initial work may be running more simple models than that doing the adversarial review
  and merge. Therefore at this point better ways of solving a problem may come to light.
  It is acceptable for hunt for this and implement them at this stage. Ask the human
  reviewer as needed when doing this. We want the best version of the approach going into
  the release. Once any fixes have been applied after the review ends, it is OK to
  increment the version and deploy the new release to PyPI.
- Versions come from git tags via setuptools-scm, using semantic versioning. Pushing a
  `vX.Y.Z` tag publishes to PyPI.
- **Release order (Rob, 2026-12-10):** run the full tests locally; merge `dev` into `main` (in a
  worktree of its own, never by switching branches in a checkout another session uses) and push
  `main`; wait for GitHub's `tests` run on `main` to pass on that commit; only then push the
  tag. The tag run does not test again: it checks that `main`'s run passed on the same commit
  and publishes (a tag on a commit without one fails before publishing). Then post the release
  message on GitHub. Always verify your proposed new version number with the
  human managing the project.
- You will write a release message that succinctly summarises the changes in the release.
  This will be placed in the release message on GitHub. You will also maintain a Changelog.md
  that is designed to be read by a human who wishes to see the evolution of the project.
  The changelog must be very succinct and orderly. You have a tendency to be over-complete.
  Do not do this. Place links to issues and links to release messages for people who may
  wish more information.

# Environment

- Use `uv`. The virtual environment lives **outside Dropbox**, because a venv cannot be shared
  between machines or operating systems. On the Mac, run:
  `export UV_PROJECT_ENVIRONMENT=~/uv_venvs/raycrafter_mac` and then `uv sync --extra dev`.
- `uv.lock` is committed so that every developer gets the same environment.
- `rm` and `mv` are aliased to interactive versions on Rob's machines, so use `rm -f` / `mv -f`.


# Agent workflow and `agent_docs/`

`agent_docs/` is a map of the code and its decision log, split into topics (bench, gui, optics,
...), so an agent can start work without reading the whole code base. It is written tersely,
for agents only; `agent_docs/README.md` defines its abbreviations. `AGENT_WORKFLOW.md` explains
the scheme to humans. For every task:

1. **Orient.** Read `agent_docs/README.md`, then only the topic files its "Typical tasks" table
   names for the task. Do not read other topics' files or logs unless the task touches them.
2. **Propose.** Say what you will change and which files you expect to touch (one line is
   enough for a small fix). Changing `OpticalState`, a "hot file" listed in the README, or more
   than one topic needs Rob's agreement before parallel work on those topics.
3. **Read the code you need.** The code is the truth: if a topic file disagrees with it, fix
   the topic file.
4. **Change and test** as usual (tests, pre-commit).
5. **Update the docs in the same commit.** Update the topic's map, "How to add" and "Rules"
   sections if they changed. A new module goes in exactly one topic, in the README's table and
   that topic's map (`tests/test_unit/test_agent_docs.py` checks this). If a decision was made,
   append an entry to the topic's log.
6. **Hand off.** At the end of substantial work, post a short comment on the issue: what was
   done, what was tried and rejected (and why), what is left, and the test results.

The decision log records significant decisions and why they were made, so the history of the
project can be traced later (e.g. for a paper).

- **Add an entry** for a decision someone might later ask "why?" about: architecture,
  dependencies, tooling, physics approximations, Optiland workarounds, or something tried and
  abandoned. Do not log routine changes or bug fixes; git and the issues record those.
- **The log describes the software as it is now.** Add new entries at the end of the topic's
  log. When a decision is reversed or changed, edit or remove the entry it replaces in the same
  commit, so that no entry describes behaviour that no longer exists; git keeps the old text.
  Where the old choice is worth knowing about, say so in the `W:` line as an alternative
  rejected (e.g. "stayed in place mode until Esc: rejected, ..."). Likewise, remove an entry
  when the feature it describes is removed.
- **Format**: at most about 5 lines, dates YYMMDD, terse (see `agent_docs/README.md`):

  ```
  ### YYMMDD Short title (#issue)
  D: what was decided.
  W: why, including alternatives rejected.
  ```
- Ask Rob before logging a decision that he has not made or agreed to.
- **Parallel agents** each work in their own git worktree on their own feature branch from
  `dev`, outside Dropbox, with their own venv (see `AGENT_WORKFLOW.md`).
