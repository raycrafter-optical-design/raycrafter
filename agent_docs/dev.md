# dev: tooling, tests, CI, branches, releases, OL upgrades, Zemax checks

## Scope
`raycrafter._version` `raycrafter.updates` `raycrafter.shortcuts` `pyproject.toml` `uv.lock` `.pre-commit-config.yaml` `.github/workflows/test_and_deploy.yml`
`tests/` layout and `tests/conftest.py`, `optiland_fix.md` `Changelog.md`. Workflow rules:
CLAUDE.md (authoritative).

## Environment and commands
- Mac: `export UV_PROJECT_ENVIRONMENT=~/uv_venvs/raycrafter_mac; uv sync --extra dev`. The venv
  lives outside Dropbox. Each git worktree needs its own venv (`~/uv_venvs/raycrafter_<name>`),
  else the editable install points at another checkout. Worktrees go outside Dropbox.
- `uv run pytest` (a minute or two); `uv run pre-commit run --all-files` (ruff, ruff-format,
  lenient mypy, codespell, file hygiene).
- Warnings are errors in tests (except OL's own DeprecationWarnings).

## Tests
- `tests/test_unit`: fast, no display. `tests/test_integration`: `gui/` (headless Qt, see gui.md)
  and `test_report.py`. `tests/conftest.py`: `hide_open_windows` (session; keeps tests away from
  a real open window) and `focused_model` (one ACT508-200-A, 10 mm beam, autofocused; built with
  `tests/act508.py`: `act508_model` / `act508_bench` are the old single-lens bench, as `OpticalModel()` and
  `Bench()` start with the default design).
- Physics checks (`test_physics`) must always pass. Bug fix -> a test that would have caught it.

## CI and branches
- CI (`test_and_deploy.yml`): lint + tests on Linux, Python 3.12, Qt offscreen with apt libs;
  runs on pushes to `main`, PRs, tags, manual. Not on `dev` or feature branches.
- `main` <- `dev` (long jobs) <- feature branches (risky work). PRs target `dev`.
- Versions: setuptools-scm from tags; pushing `vX.Y.Z` publishes to PyPI (Trusted Publishing). `raycrafter._version` makes
  `__version__` (About box, `state` header) come from git when run from a checkout (editable
  installs go stale), else from metadata; tests: `tests/test_unit/test_version.py`.
  Merging to `main`, tagging, releasing: Rob's explicit approval.

## OL
Pinned `optiland>=0.6.3,<0.7`. Every workaround in one marked place + an entry in
`optiland_fix.md`; checked at every release (CLAUDE.md "Releases").

## Zemax checks
Checks needing a Zemax licence are GitHub issues labelled "Test in Zemax"; results can become
reference tests.

## The evaluation repository
`raycrafter-optical-design/evaluation` (beside this repo) holds the evidence against Zemax. One
owner for each thing:
- RaCr owns its calculations; evaluation calls `raycrafter` (pinned to a commit recorded in each
  result) and never reimplements them.
- Evaluation owns Zemax files, reference output, tolerances, verdicts and pages.
- Optiland problems are described there (its list of issues found); `optiland_fix.md` lists only
  what RaCr works around.
- Zemax file preparation (tilts, pickups, configurations, unfolding) is done there until RaCr
  needs it, then moves here.
After a change to numbers it compares (spots, footprints, wavefront, Strehl), re-pin and re-run
it there (its README).

## Log
### 261123 Tooling for the first package
D: start from the NIU python-cookiecutter. pre-commit: ruff (format 100, lint 120), lenient mypy,
codespell. No check-manifest. CI: Linux, Python 3.12. `uv.lock` committed.
W: tools cost nothing when agents run them; clean diffs for humans. setuptools-scm already
includes tracked files; a test checks the catalogue is in the wheel. Small CI matrix until users.

### 261123 Versioning and release
D: semver from git tags (setuptools-scm); first release v0.0.1, published by CI on tag push.
W: a proof of principle; the number should not suggest more.

### 261123 Package layout for the first release
D: pilot's three files -> `c` (state, OL building, analyses, OM; no Qt), `l`, `r`, `g`. Drawing
geometry for GUI and report lives once in `c.plot_geometry`.
W: each subpackage usable alone; files ~<500 lines; GUI and report can't draw differently.

### 261123 Work on main for now
D: commit to `main`; branches only when needed.
X: superseded by 261123 "dev branch and fewer CI runs".

### 261123 Qt in CI without XVFB
D: CI uses Qt's offscreen platform + apt Qt libs (libEGL etc.), no XVFB.
X: XVFB part of "Tooling for the first package".
W: runner lacked libEGL; tests never needed a display.

### 261123 dev branch and fewer CI runs
D: small changes on `main`; long jobs on `dev`, merged when done. Feature branches (risky only)
and all PRs into `dev`. CI on pushes to `main`, PRs, tags, manual; newer push cancels older run.
X: "Work on main for now".
W: testing every push was excessive; pre-commit + local pytest check each commit.

### 261123 Require Python 3.12+
D: `requires-python >=3.12`; 3.11 dropped.
W: on 3.11 numba emits `NumbaIRAssumptionWarning` compiling OL's conic code (an error under
warnings-as-errors). CI only ran 3.12. Rob chose to drop rather than filter or report.

### 261124 "Test in Zemax" issues
D: checks needing a Zemax licence -> issues labelled "Test in Zemax", each saying what to compare
and how (e.g. #4, #5). Results can become reference tests.
W: not every developer has Zemax; these checks back our Zemax-agreement claims.

### 261128 agent_docs name code, with no line counts; a cross-topic checklist
D: docs point to code by module, class or function name only. The README has a checklist for
adding something to a design.
W: Rob's choice: names can be grepped, counts went stale. Features that add to the OS cross
nearly every topic, and their touch points had to be searched for each time.

### 261129 Evaluation against Zemax: one owner for each thing (evaluation#3)
D: as in "The evaluation repository" above. SMOD4.5 shows RaCr beside OL, with the file unfolded
and its ideal objective widened (stated on the page). Rob agreed.
W: no second copy to drift: its pages showed OL's wavefront wrong off axis after RaCr had
corrected it, and #1248 was described in both repos. Widening lenses on import stays rejected
(files.md 261124, #20): the comparison states the one change it needs.

### 261202 Upstream drafts are evaluation issues, not local files
D: a draft upstream report or comment is an `Upstream` issue in the `evaluation` repo, with
reproduction, versions, our patch and the proposed text; Rob posts it. Rule in CLAUDE.md.
W: Rob's choice: the evaluation repo holds the ground truth of our patches; Desktop files
were lost from the record.

### 261202 Fixed edge cases get a bench compared with Zemax in `evaluation` (#129, #193)
D: such a fix gets a `designs/from_raycrafter/` bench there; re-run every 2-3 releases for now,
every release eventually; Rob starts the runs (CLAUDE.md, "Tests"). Rob asked.
W: public, shows what works, and catches drift; our own tests only compare with ourselves.

### 261206 `__version__` from git in a checkout (`raycrafter/_version.py`)
D: if the package sits in a git work tree whose root has our `pyproject.toml` (and `.git`),
`__version__` = our own `git describe` parse (setuptools-scm's string; a test compares), else
installed metadata. No `.git` (wheel): no subprocess. Git gets 2 s; nothing raises.
W: an editable install keeps the version stamped at install time and `uv run` does not re-stamp it,
so Rob's About box said 0.0.9.devN after v0.0.10. Rob approved. setuptools-scm stays dev-only and is
not called at runtime (review 16: 16 ms import + 40-160 ms, git timeout 40 s; describe ~12 ms).
N: the old `.gitignore` line `**/_version.py` (for a setuptools-scm version file we never wrote) is gone.

### 261209 Update notice: PyPI check, release-notes link, "Update and restart" (#329)
D: `raycrafter.updates` (Qt-free: `latest_release` from PyPI's JSON, `detect_install`, `update_script`) and
`g.update_notice` (`UpdateChecker`, `UpdateNotice` in the status bar; Help entries). Started in `g.app.main`
only for release builds (`is_release_build`), at most daily, in a thread; QSettings keep the switch and last check.
The button closes the window (unsaved-changes prompt applies) then runs a script that waits for the PID, runs
`uv tool upgrade raycrafter` (or `pip install --upgrade`), and reopens `python -m raycrafter`.
W: Windows cannot replace files of a running program, hence the script that outlives the window. `uvx` and
uv-not-on-PATH get the command to type instead. Own version compare (plain `N.N.N`), no `packaging` dependency.
Extras measured: MCP ~25 MB, CAD ~225 MB installed (base ~1.27 GB), both stay optional extras. The Windows
script is untested on Windows (POSIX one is run by `test_updates`).

### 261209 MCP is a default dependency (#329)
D: `mcp` moved from the `mcp` extra into `dependencies` (~25 MB); `raycrafter[mcp]` stays as an empty alias.
W: Rob: the agent link is a core feature and the cost is 2% of the install; old instructions keep working.

### 261209 Windows shortcuts from Help (#329)
D: Help > "Create desktop and Start menu shortcuts" (Windows only) makes two `.lnk` files via PowerShell's
`WScript.Shell`, target `pythonw -m raycrafter` of the running environment, icon `~/.raycrafter/raycrafter.ico`
(drawn from `make_app_icon` with Pillow). `app.log_without_console` sends output to `~/.raycrafter/raycrafter.log`.
W: no console window for novices; no new dependency; works for uv tool and pip. Not run on Windows; the
folders come from `GetFolderPath` because the desktop is often OneDrive-redirected. Rejected: a `gui-scripts` entry.

### 261209 Update notice: release review fixes (0.0.12)
D: a uv tool environment is known by its `uv-receipt.toml` (Windows keeps tools in `%APPDATA%\uv\data\tools`, which the path rule
missed, so the button ran pip there); a Python without pip is updated with `uv pip install --python` (or not offered); the CAD
extra is pinned to this version; HTTP protocol errors count as no answer. The POSIX script deletes itself, logs to
`UPDATE_LOG`, and on a failure reopens RayCrafter anyway with `RAYCRAFTER_UPDATE_FAILED` set, which `g.app` turns into a warning.
W: review: the POSIX failure was silent and left RayCrafter closed. Left: the notice, the last status-bar widget, moves the
readouts when it appears (GUI rule); the Windows script is still untested on Windows.

### 261210 Release order: tag only after main's CI passes; tag runs do not re-test
D: `test_and_deploy.yml`: on a tag the `test` job is skipped; `main_passed` (gh run list --workflow tests --branch main
--commit <sha> --status success) must find a green run, then build and publish. CLAUDE.md "Releases" gives the order.
W: Rob: the tag run re-tested the commit main was testing (30-50 min each). Pushing the tag only after main is green keeps
the guarantee that nothing untested reaches PyPI.
