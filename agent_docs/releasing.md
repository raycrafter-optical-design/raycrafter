# releasing: what to do for a release (read only when preparing one)

**Before 0.2.0 is released**, everything in [issue #455](https://github.com/raycrafter-optical-design/raycrafter/issues/455) must be in place: it changes how releases are tested against the `evaluation` repo.

## The Cousa's published lenses are not on `main`

- The commit "Keep the Cousa's published lenses out of main until their licence is clear" is on `main` only. While it
  stands, `main` must not be merged into `dev` (so skip the merge back after a tag): it would take the lens out there too.
- Once the licence is given, revert that commit on `main` (`git revert <commit>`); then merging back is safe again.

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
- **Great Red Spot.** Run `uv run python scripts/update_red_spot.py`: it refreshes
  `STORED_RED_SPOT` in `raycrafter/core/jupiter.py` (the eyepiece view, #417) from IMCCE's JGRS
  service. The window fetches a fresh value itself when Jupiter is shown; the stored one is for
  no network and for scripts. Commit the changed line.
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
- **Release order (Rob, 2026-12-10):** push `dev`, start GitHub's tests on it
  (`gh workflow run tests --ref dev`; they run on Linux, where fonts and rounding differ) and
  run the full tests locally at the same time; fix what either finds; merge `dev` into `main` (in a
  worktree of its own, never by switching branches in a checkout another session uses) and push
  `main`; wait for GitHub's `tests` run on `main` to pass on that commit; only then push the
  tag. The tag run does not test again: it checks that `main`'s run passed on the same commit
  and publishes (a tag on a commit without one fails before publishing). Then post the release
  message on GitHub. Always verify your proposed new version number with the
  human managing the project.
- **After pushing the tag, merge `main` back into `dev` and push `dev`.** The tag is on a commit
  of `main`; until `dev` contains it, git on `dev` cannot see it and dev builds are numbered
  from the release before. The merge changes no files. Never move a published tag.
- You will write a release message that succinctly summarises the changes in the release.
  This will be placed in the release message on GitHub. You will also maintain a Changelog.md
  that is designed to be read by a human who wishes to see the evolution of the project.
  The changelog must be very succinct and orderly. You have a tendency to be over-complete.
  Do not do this. Place links to issues and links to release messages for people who may
  wish more information.
