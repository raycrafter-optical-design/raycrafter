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
- CI (`test_and_deploy.yml`): lint + tests on Linux, Python 3.12, Qt offscreen with apt libs;
  runs on pushes to `main`, PRs, tags, manual. Not on `dev` or feature branches.
- `main` <- `dev` (long jobs) <- feature branches (risky work). PRs target `dev`.
- Versions: setuptools-scm from tags; pushing `vX.Y.Z` publishes to PyPI (Trusted Publishing). `raycrafter._version` makes
  `__version__` (About box, `state` header) come from git when run from a checkout (editable
  installs go stale), else from metadata; tests: `tests/test_unit/test_version.py`.
  Merging to `main`, tagging, releasing: Rob's explicit approval.

## OL
Pinned `optiland>=0.6.3,<0.7`. Every workaround in one marked place + an entry in
`optiland_fix.md`; checked at every release ("Releases" below).

## Zemax checks
Defined in CLAUDE.md ("Checks that need Zemax"): each check is a design in the evaluation repo's
`designs/from_raycrafter/`, run in Zemax by its script make_zemax_reference.py, never by hand. Rob
runs them: the issue is labelled "Test in Zemax", added to tracking issue #176, and names the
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
     Issues "Upstream".
  5. Run the full tests and pre-commit hooks.
  Only then start the adversarial code review below. Update the "last checked" date in
  `optiland_fix.md` even when there is no new release.
- When it is time for a new release, you will first conduct an adversarial code review of
  work down between now and the last release. The main tasks of the review will be to find
  bugs that may have been introduced and check that there are no mistakes in the optical
  principles underlying the work. It is one cold Opus reviewer (not the sessions that wrote
  the code), working through the diff since the last release grouped by topic. Its main job
  is what the merge-time checks cannot see: features that are each sound but clash, the
  physics, and the design as a whole. You should also verify that the changes made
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

## Log
In `log/dev.md`: read it only before changing or reversing a decision; add new entries there.
