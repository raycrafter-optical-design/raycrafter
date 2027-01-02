# tolerancing: holder specs and Monte Carlo from a design

## Scope
`c.tolerancing` `c.tolerance_analyses` `c.tolerance_terms` `c.tolerance_coverage` `c.mirror_errors` `c.tolerance_advice` `c.tolerance_adjustments`; the tolerance set itself (`c.tolerance_set`) is bench.md.
Tests: unit `test_tolerancing` (+ `tests/scan_lenses.py`, #252's scan lenses D and original) `test_tolerance_analyses`
`test_mirror_errors` (against a folded trace of its own) `test_tolerance_coverage` `test_tolerance_adjustments`;
integration `test_tolerance_run` (Monte Carlo, report).

## Map
- `c.tolerancing` (#252): one build and its criterion. `field_grid` -> `FieldGrid` (13 points, 5 for one scanner:
  axis, +-x/+-y at half and full field, 4 diagonals at full, from the largest fld; criterion
  wavelengths); `tolerancing_unavailable_reason` (no lens, a design that collects light, a line focus: said before the dialog, #611); `evaluate_build(OS, grid, errors, gaps)` ->
  `BuildResult` (judged at the EP when it is separate, #253; `image_z_mm` and `refocus_mm` are of
  that plane; `_plane_moved` keeps the EP in its gap): in a design that magnifies (`FieldGrid.sets_object`, `magnifies_object`, #611) the object put at its best distance after them with the IP held (`object_change_mm`), the shimmed gaps set first (`_set_gap`: parabolic search of the fields' mean
  wavefront variance at their common focus, within +-`GAP_SEARCH_SPAN_MM` and
  `MIN_COMPENSATOR_GAP_MM` above touching; put at an end of that range: `BuildResult.gaps_at_limit`), then the IP refocused on the build's own focus
  (waves from `judged_waves`: RMS and refocus over quadrature points, a cut pupil's found once per build, #530)
  (`own_focus.best_common_focus_mm`: minimax of the Marechal estimate over the fields, from each wave's
  exact variance parabola in defocus), then the PSF-peak Strehl ratio of each field, summed over the same points
  where the wavefront is not too steep (`strehl(over_quadrature=True)`, evaluation #275)
  (`STREHL_PUPIL_SAMPLES`, refined at `FINE_PUPIL_SAMPLES` where steep) and the focal surface
  (tilt, P-V, flatness), axis image shift and angle, field scale, and `refocus_mm` (focus
  travel: from where `perturbed` put the IP, which gap/thickness errors and the shim move with the
  rear; the EP goes with the lens behind it). The refocus steps go on until one is under
  `REFOCUS_TOLERANCE_MM`, or for fast light under what costs `REFOCUS_STREHL_LOSS` (#593) (1 um costs a quarter at NA 0.67) (cap `REFOCUS_MOST_STEPS`, then `BuildResult.refocus_converged` False, and a
  note and `MonteCarloResult.unconverged_builds`, #281). Grid points off the y axis are beams leaning their way, swung by `swung_to_angle` to the
  whole angle (pivot and vignetting as in y). Source errors move the grid's light per build
  (`moved_light`). Scanners (#375): y = fast scanner's angle, x = slow one's; one scanner: the 5
  `LINE_POINTS` along its scan only (#388), the focal surface then fitted along the line
  (`LINE_FOCI_SPREAD`); `half_field_mm` = half the distance between the +-y points' images
  (along the scan, also in x), wherever they are in the grid.
- `c.tolerance_analyses` (#252): `run_tolerance_analysis(OS, progress, monte_carlo)` (`builds_only=True`:
  the same Monte Carlo builds and nothing else; the searches make them faster, `c.quick_builds`, #593) ->
  `ToleranceResult` (`to_dict` for Bench/MCP): sensitivity refocus-only and compensated
  (`SensitivityRow`, x/y twins of a round design computed once, `is_round`: never with a
  fold, else by the one rule `c.zmx_export_fields.is_round_about_axis`: tilted plate, OAP, obstruction,
  cylinder, rectangle), auto-pick of a
  gap to shim (`AUTO_PICK_GAIN`; the two costliest focal-length errors; no gap inside an asm), holder spec / inverse sensitivity (`HolderLimit`: the size
  at which the worst Strehl drops by `strehl_drop`, log-log bracket search to
  `MOST_LIMIT_FACTOR` x tolerance), seeded Monte Carlo (`MonteCarloResult`, uniform in each
  +-tolerance, with a refocus-only twin when gaps are shimmed: its gaps have their own error, drawn from
  a stream apart, `GAP_DRAWS_STREAM`, so the other draws stay; 0 builds in the set = none). The errors: `c.tolerance_terms.error_terms` (the source's
  first, element index `SOURCE_INDEX` = -1: name it with `ToleranceResult.name_of`, never
  `element_names[i]`);
  `evaluate_errors` = what-if of one set of errors against the design (the source's under `SOURCE_INDEX`; `notes` only when a
  given error of the source changes nothing). A tilt of a finite object is left out, and `OBJECT_TILT_NOTE` says so (#257). With a separate EP:
  `ToleranceResult.evaluation_z_mm` (in `to_dict` only then), `EVALUATION_PLANE_NOTE` in `notes`,
  and the report, GUI tooltip and summary name the EP as the refocused plane.
- `c.tolerance_advice` (#252): `advise(ToleranceResult)` -> `ToleranceAdvice`, the verdict:
  quality of a build (Monte Carlo p10/p50, else estimated from the sensitivities), each
  error's `HolderAdvice` status (`MUST` limit < tolerance, `CARE` within `CARE_FACTOR`,
  `RELAXED`), `ShimAdvice` (gap change covering 90/95 % of builds; `helps` False: the shims win under
  `WORTH_STREHL` over refocus alone, or no more than chance (paired bootstrap, `_is_beyond_chance`, #641), all of them together, so the report says they need not be
  adjustable; `runs_to_limit`: over `MOST_AT_LIMIT` of builds end at the range's end, so no range is given), focal tilt and edge
  defocus, image shift, refocus travel. `result_and_advice` = every number for Bench/MCP.

- `c.tolerance_adjustments` (#642): `plan_adjustments(OS, grid, progress)` -> `AdjustmentPlan` | None: greedy, on `c.build_model`'s
  builds: a mirror's tip+tilt, its turn, a lens's centring, a gap; Strehl ratios traced (`TRACED_BUILDS` at each step), model only
  chooses. None: separate EP, return pass, `sets_object`. Run last in `run_tolerance_analysis`, if builds lose `WORTH_STREHL`
  (`is_worth_asking`) -> `ToleranceResult.adjustments`; card `r.tolerance_adjustable`. The searches' `c.adjustments` is separate (no mirror angles).
- Coarse and fine alignment (#642): `ToleranceSet.mirror_coarse_tilt_deg` / `mirror_fine_tilt_deg` (10', 3'; angles of every mirror
  without its own; `tilt_deg` is lenses' only), `has_fine_alignment` -> `ErrorTerm.fine_tolerance`; `fine_terms_of` + same seed ->
  `ToleranceResult.fine_alignment`, if those angles cost `WORTH_STREHL` summed. All else is coarse. `ToleranceResult.is_complete`: both done.
- Field curvature and tilt counted or not (#646): `FieldGrid.own_focus` (`field_grid` sets it from `c.own_focus`), then each point is
  judged at its own focus (`_at_own_foci`), a shim set for it; the IP still goes to the best common plane (travel, tilt, flatness).
  Each build also has the other way: `BuildResult.other_way_strehl` (`evaluate_build(with_other_way=True)`) ->
  `MonteCarloResult.other_way_strehl` -> `ToleranceAdvice.other_way_*`, `ignores_field_curvature`. `c.build_model`: `focus_groups` (lights
  that share a focus), at the smallest RMS, so a poor image is a little too low.
- `c.tolerance_coverage` (#614): `checked_parts` -> `CheckedPart` for the source and **every** element: errors
  tried, kinds not tried and why, `is_unchecked_optic` (a lens, mirror or cube taken as perfect: the report
  warns). In `ToleranceResult.checked_parts` / `to_dict`. A new element kind needs its `part_kind` and `_reason`.
- `c.mirror_errors` (#613): a mirror's errors -> `MirrorMisalignment` (offset and rotation in the path's axes in
  front, about where the axis meets the face), applied by `c.mirror_optiland.displace_mirror`: the moved face
  reflects, the light is unfolded through the **design's** plane, so axis and other parts stay put. `met_from_behind`:
  the same fold on a way back. Tolerances: `c.tolerances.mirror_tolerances` (mounting values of the set; turn =
  tilt; focal length 1 %, curved only), `MIRROR_ERRORS_OF_TOLERANCE` (decentre also along z).

## Rules and pitfalls
- An error an element cannot have is refused (`perturbed`), never ignored: an ignored one looks harmless (#613).
- The dialog (`g.tolerance_actions`) saves the whole of what it shows: a saved choice it has no entry for
  (several gaps, a script's wavelengths) must be an entry of its own, kept unless another is picked.
- "9 builds in 10" of a range is the 5th to 95th percentile; of "up to", the 90th.
- **Tolerancing (#252)** takes minutes: never on the fast or slow path, only on request, in a
  worker (`r.tolerance_process`) or a background tool. It judges each build at the IP, or at a
  separate EP (`evaluated_state` of the build, #253: the EP is the plane refocused, the IP stays
  put, lenses behind the EP score 0 unless a stop behind it sets the pupil). A new kind of build error goes in `c.perturbation.ERROR_KINDS` (applied in
  `perturbed` or `misalign`), a tolerance for it in `c.tolerance_set.TOLERANCE_NAMES` and
  `ERRORS_OF_TOLERANCE`, its default in `c.tolerances.lens_tolerances`, its words in
  `c.tolerance_terms.ERROR_WORDS` and the report's `TOLERANCE_WORDS` / `ERROR_OF_COLUMN`.
  A cylindrical or rectangular lens (#402) also has `turn_deg`: turned about its own axis after
  its placing (`misalign`: `rotation_xy(tilt) @ own_turn @ rotation_z(turn)`), default
  `c.tolerance_set.DEFAULT_TURN_DEG` (0.5 deg, log 261220), 0 and no term for a round lens; the
  report's Turn column only when some lens has one; a file without it reads as the default
  (`OPTIONAL_ELEMENT_FILE_KEYS`, and an `included` of every older kind gains it). Checked
  against Zemax: evaluation `cylinder_crossed_pair` `perturbed`.
  The source (#254) is "element -1" in terms and errors: never index a list with a term's
  `element_index` (-1 is the last element); `ToleranceResult.name_of`.
- A beam splitter cube (#592) has no error of its own but the gap behind it: the others are zero in a set, refused if given
  (`set_element_tolerances`, `perturbed`), and the results say so (`CUBE_NOTE`).
- A design with a return pass (return_pass.md, #588) has one set of errors per part, met
  on both passes with the right signs (`c.return_pass_errors`): never give errors to a return element.

## Log
In `log/tolerancing.md`: read it only before changing or reversing a decision; add new entries there.
