# dev: tooling, tests, CI, branches, releases, OL upgrades, Zemax checks

## Scope
`raycrafter._version` `raycrafter.updates` `raycrafter.shortcuts` `pyproject.toml` `uv.lock` `.pre-commit-config.yaml` `.github/workflows/test_and_deploy.yml`
`tests/` layout and `tests/conftest.py`, `optiland_fix.md` `Changelog.md`. Workflow rules:
CLAUDE.md (authoritative).

## Environment and commands
- Mac: `export UV_PROJECT_ENVIRONMENT=~/uv_venvs/raycrafter_mac; uv sync --extra dev`. The venv
  lives outside Dropbox. Each git worktree needs its own venv (`~/uv_venvs/raycrafter_<name>`),
  else the editable install points at another checkout. Worktrees go outside Dropbox.
- `uv run pytest -n auto` (whole suite, parallel, ~4 min; pytest-xdist), `uv run pytest <files>` for a few; `uv run pre-commit run --all-files` (ruff, ruff-format,
  lenient mypy, codespell, file hygiene).
- Warnings are errors in tests (except OL's own DeprecationWarnings).

## Tests
- `tests/test_unit`: fast, no display. `tests/test_integration`: `gui/` (headless Qt, see gui.md)
  and `test_report.py`. `tests/conftest.py`: `hide_open_windows` (session; keeps tests away from
  a real open window) and `focused_model` (one ACT508-200-A, 10 mm beam, autofocused; built with
  `tests/act508.py`: `act508_model` / `act508_bench` are the old single-lens bench, as `OpticalModel()` and
  `Bench()` start with the default design). `tests/vane_references.py`: vaned benches and the
  dense traces their RMS spot references come from (`python -m tests.vane_references`).
- Physics checks (`test_physics`) must always pass. Bug fix -> a test that would have caught it.

## CI and branches
- CI (`test_and_deploy.yml`): lint + tests in 4 parts side by side (`tests/ci_plugin.py`: `RAYCRAFTER_TEST_PART=2/4`; it also logs the memory, as a machine that runs out just stops) on Linux, Python 3.12, Qt offscreen with apt libs;
  runs on pushes to `main`, PRs, tags, manual. Not on `dev` or feature branches.
- `main` <- `dev` (long jobs) <- feature branches (risky work). PRs target `dev`.
- Versions: setuptools-scm from tags; pushing `vX.Y.Z` publishes to PyPI (Trusted Publishing). `raycrafter._version` makes
  `__version__` (About box, `state` header) come from git when run from a checkout (editable
  installs go stale), else from metadata; tests: `tests/test_unit/test_version.py`.
  Merging to `main`, tagging, releasing: Rob's explicit approval.

## OL
Pinned exactly: `optiland==0.7.1` (never a range). Every workaround in one marked place + an entry in
`optiland_fix.md`; checked at every release (`releasing.md`).

## Zemax checks
Defined in CLAUDE.md ("Checks that need Zemax"): each check is a design in the evaluation repo's
`designs/from_raycrafter/`, run in Zemax by its script make_zemax_reference.py, never by hand. Rob
runs them: the issue is labelled "Test in Zemax" and names the
designs, the numbers expected and what counts as a pass.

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

## Releases

See `releasing.md` (read only when preparing a release).

## Log
In `log/dev.md`: read it only before changing or reversing a decision; add new entries there.
