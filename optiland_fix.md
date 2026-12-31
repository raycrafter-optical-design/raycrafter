# Optiland fixes and workarounds

Every place where RayCrafter works around an Optiland bug or gap, and every upstream fix we are
waiting for. Optiland lives at <https://github.com/optiland/optiland> (formerly
`HarrisonKramer/optiland`).

**One description per problem.** What was found, with its reproduction and evidence, is written
in the evaluation repository's
[`upstream/optiland_issues_found.md`](https://github.com/raycrafter-optical-design/evaluation/blob/main/upstream/optiland_issues_found.md)
("evaluation issue N" below). This file lists only what RayCrafter's code works around: where,
and when to remove it.

Each entry names its tracking issue in the evaluation repository (label `Upstream`), which
says what is patched and why, and what to do upstream. What to do at an Optiland release is in
evaluation's [`upstream/FILING.md`](https://github.com/raycrafter-optical-design/evaluation/blob/main/upstream/FILING.md).

Pinned version: **0.7.1** exactly (`pyproject.toml`). Last checked for a newer release: 2026-12-31
(0.7.1, released 2026-12-22, is the latest). Entries that say "still 0.7.0"
hold for 0.7.1 too (the four "still needs" tests and every `upstream/repro_*.py` of the evaluation
repo were run on it; for the other entries its code was checked).

How this file is used: see "Optiland" under Workflow in `CLAUDE.md`. Add an entry when a
workaround is written; when an upstream fix is released, remove the workaround and move its
entry to "Retired".


## Active workarounds

### An even asphere warns of the rays that miss it
- **Tracked in:** [evaluation#223](https://github.com/raycrafter-optical-design/evaluation/issues/223) (found in the move to 0.7.0, 2026-12-22).
- **Where:** `raycrafter/core/optic_builder.py`, section "Optiland's even asphere"
  (`_QuietEvenAsphere`), put on every surface with aspheric terms.
- **Problem (0.7.0):** for a ray beyond the rim of an even asphere's base conic, the iteration
  takes the square root of a negative number in `EvenAsphere._base_terms`: the ray is rightly
  lost (NaN), but NumPy warns "invalid value encountered in sqrt" (a beam of 80 mm on ACL2520U-A
  at 25 deg). A sphere's trace says nothing of the rays that miss it.
- **Workaround:** the asphere's `distance` runs in `np.errstate(invalid="ignore", over="ignore")`.
  Being a subclass, it keeps the trace off Optiland's compiled trace (exact types only), as
  RayCrafter's other subclasses already do.
- **Upstream status:** drafted in evaluation#223 (not filed): the root in `_base_terms` under
  `np.errstate`, as the sphere's intersection is quiet.
- **Remove when:** a release traces an asphere quietly:
  `test_a_beam_wider_than_an_asphere_is_clipped_without_trouble` (`test_aspheres.py`) then
  passes with Optiland's own `EvenAsphere`.


### Zemax reader: glasses Optiland lacks, pickups and fixed semi-diameters
- **Tracked in:** this entry only: none of it is an Optiland bug. The lookup is strict by design (as
  Zemax's is), and the pickups and fixed semi-diameters are Optiland reading more of a file than
  0.6.3 did. The bug once tracked with it (evaluation#95) is fixed: see "Zemax reader takes the
  placeholder nd/vd for the glass's own" under Retired.
- **Where:** `raycrafter/core/zmx_optiland_text.py` (`for_optiland`, `raycrafter_glasses`),
  used by `zmx_import._read_optic` and `prescription.prescription_from_zmx_text`.
- **Problem (0.7.0):** the reader looks a catalogue glass up by its exact name in the file's
  `GCAT` catalogues, but its database lacks many of Zemax's glasses (SILICA, LightPath's BD2 and
  VIG06, GERMANIUM, Schott's old K50 and BASF2). With no n_d and V_d on the `GLAS` line, as in
  the vendors' files, or with OpticStudio's placeholder (1.5, 40) there (from 0.7.1), it refuses
  the file. It also applies pickups, which point at the file's surface numbers (RayCrafter's unfolding
  renumbers the surfaces), and gives any fixed `DIAM` between two different media a round
  aperture (a wall into water too, where RayCrafter decides itself, #223).
- **Workaround:** before Optiland reads the text, each `GLAS` line of a glass RayCrafter has gets
  RayCrafter's n_d and V_d (an infrared glass whose data miss the visible: its index at the first
  of 1, 2, 4, 10 um, V_d 0), each pickup is taken out (the file holds the solved values), and
  each fixed semi-diameter is made automatic; then each surface is given RayCrafter's own
  material of its glass, and the rays are aimed paraxially (RayCrafter aims the beams itself).
- **0.7.1:** a glass Optiland lacks beside the placeholder (1.5, 40) refuses the file. For one
  RayCrafter lacks too, V_d is written as 40.001 (`_without_placeholder`), so that RayCrafter's own
  refusal names the glass, and an unknown medium in front of the object still only gets a note.
  It is for the message only (2026-12-25): without it, one test of the glass, ZMX and immersion
  tests fails, `test_a_glass_no_catalogue_has_is_not_supported`, on Optiland's wording.
- **Upstream status:** nothing to report (by design: the strict lookup, with `agf_dirs` for
  Zemax's own glass files).
- **Remove when:** the reader takes Zemax's glasses by name (it has their data, or reads a
  file's AGF), after which `with_glass_numbers` can go; the pickup and semi-diameter steps stay
  while RayCrafter unfolds files and decides floating apertures itself.


### A floating stop's real aiming fills its clear aperture
- **Tracked in:** RayCrafter [#557](https://github.com/raycrafter-optical-design/raycrafter/issues/557);
  [evaluation#244](https://github.com/raycrafter-optical-design/evaluation/issues/244) (Zemax's
  result); the `Upstream` draft is
  [evaluation#259](https://github.com/raycrafter-optical-design/evaluation/issues/259).
- **Where:** `raycrafter/core/zmx_import_object.py`, section "Optiland workaround (#557)"
  (`_aimed_at_floating_stop_semi_diameter`, used by `_marginal_ray_sine`).
- **Problem (0.7.1, same on `main` a20e313):** with "float by stop size", the real ray aimers
  (`iterative`, `robust`) aim at the stop's own physical aperture where it has one
  (`FloatByStopStrategy.calculate_stop_radius` returns its `r_max`), else at half the stop
  diameter (`aperture.value`), which the paraxial pupil uses. Zemax fills the stop surface's
  semi-diameter (`DIAM`) whatever its clear aperture (`CLAP`): evaluation
  `floating_stop_diam5_clap12p7` (rays at 5.000 mm, not 12.7) and `floating_stop_diam12p7_clap5`
  (12.700 mm, 408 of 469 rays stopped by the 5 mm `CLAP`).
- **Workaround:** the import reads an object point's NA from Optiland's real-aimed marginal ray;
  for that one trace the floating stop's physical aperture is taken off, so the aim radius is
  half the aperture value, and put back after. Elsewhere RayCrafter uses its own aiming and takes
  the stop's size from `DIAM` (`zmx_import_stop.floating_stop_radius_mm`): no Optiland call to fix.
- **Upstream status:** not filed; no existing issue (related, closed: optiland#1303, whose fix
  kept the physical-aperture branch). Draft for Rob in evaluation#259.
- **Remove when:** a release aims a floating stop at its semi-diameter: then Optiland's own real
  trace of `tests/data/zemax/floating_stop_diam5_clap12p7.zmx` reaches 5 mm on the stop, and
  `test_a_floating_stop_over_a_smaller_clear_aperture_sends_rays_to_its_semi_diameter`
  (`test_zmx_import_object.py`) passes without it.


### The paraxial trace of a cylinder (toroid) uses its sphere seed
- **Tracked in:** RayCrafter [#365](https://github.com/raycrafter-optical-design/raycrafter/issues/365)
  (stage 0 findings).
- **Where:** `raycrafter/core/cylinder_optiland.py`, `give_cylinder_face` (its module docstring,
  "The paraxial section").
- **Problem (0.6.3, still 0.7.0):** the paraxial trace (`surface_group.radii`) reads only a surface's
  `geometry.radius`; for a `ToroidalGeometry` that is `radius_y`, whatever `rz` turns it by, and
  `radius_x` is never used. So a turned cylinder had the paraxial power of an unturned one.
- **Workaround:** set each cylinder's `geometry.radius` to the radius of its section in the y-z
  plane: its own radius unturned, flat turned by 90 deg (lenses turn by 0 or 90 deg only, #403);
  the real trace uses `radius` only to seed its sag iteration, so it is unchanged. The x section
  is a second build turned 90 deg (`cylinder_focus.x_section_state`).
- **Upstream status:** this is by design (the paraxial trace is of the y-z plane), not a bug; a
  toroid-aware y section is a possible feature request, not drafted.
- **Remove when:** never on its own: only if Optiland's paraxial trace takes `rz` into account
  (`test_cylinders.py` checks each section's paraxial focus against real rays at 0 and 90 deg).

### The paraxial trace ignores a surface's interaction model (black boxes, objectives)
- **Tracked in:** [evaluation#119](https://github.com/raycrafter-optical-design/evaluation/issues/119);
  RayCrafter [#266](https://github.com/raycrafter-optical-design/raycrafter/issues/266),
  [#363](https://github.com/raycrafter-optical-design/raycrafter/issues/363).
- **Where:** `raycrafter/core/interaction_paraxial.py` (the whole module), installed on a system
  only if it holds a black box or a datasheet objective (`use_interaction_paraxial`).
- **Problem (0.6.3, still 0.7.0):** `ParaxialRayTracer.trace_generic` and `Paraxial._interaction_matrix`
  use radius and indices (or an Optiland "paraxial" surface's f), never the surface's
  interaction model, so a black box has no power in focal lengths, focal points, pupils,
  f-number, Seidel sums or the wavefront's reference sphere (the evaluation's
  LSM54-850-in-system: OPD off by up to 1.25 waves). A datasheet objective is a "paraxial"
  surface to it, but one that uses the index of the medium in front, where the real rays use the
  datasheet's: magnification off by 0.3 to 0.5 % in water.
- **Workaround:** a `Paraxial` subclass whose tracer (a copy of 0.7.1's `trace_generic` with one
  branch, without its branch for Abbe lenses, which RayCrafter does not use; Optiland's propagates
  through each medium's `paraxial_transfer`, which the copy now does too) and matrices use the interaction model's own 2x2 matrix (`paraxial_matrix`); reversed
  traces its inverse. `magnification` allows for a matrix whose determinant is not n / n'.
- **Upstream status:** not filed yet (drafted for Rob in evaluation#119); same on `main` 2dfdd34.
- **Remove when:** a release uses interaction models in the paraxial trace:
  `test_optiland_still_needs_the_workaround` (`test_black_box.py`) then fails.

### Zemax reader ignores COMM (and, before 0.7.0, SQAP and non-stop DIAM)
- **Tracked in:** [evaluation#11](https://github.com/raycrafter-optical-design/evaluation/issues/11).
- **Where:** `raycrafter/core/zmx_import_surfaces.py`
  (`SurfaceExtras`, `read_surface_extras`, and their callers).
- **Problem (0.6.3):** the reader drops rectangular apertures (`SQAP`), surface comments
  (`COMM`, evaluation issue 4), and the semi-diameter (`DIAM`) of every surface except the
  stop. We read them from the file text.
- **0.7.0:** SQAP, ELAP, OBSC, SPID and every DIAM are read (#954, #929/#1017); `COMM` is still
  dropped (our issue [#1249](https://github.com/optiland/optiland/issues/1249), open). The parser
  stays: besides COMM, RayCrafter needs whether a semi-diameter is fixed, which Optiland turns
  into an aperture of its own wherever the media differ (taken out first, see "Zemax reader:
  glasses Optiland lacks, pickups and fixed semi-diameters"), and reads every aperture the same way
  for folded and straight files. The import's results on 157 ZMX files (RayCrafter's tests and
  the evaluation's designs) are the same as on 0.6.3 but for the changes explained in the move.
- **Remove when:** a release keeps `COMM`; then only the COMM part of the parser could go
  (the rest is RayCrafter's own reading).

### Ideal-lens OPD error off axis
- **Tracked in:** [evaluation#12](https://github.com/raycrafter-optical-design/evaluation/issues/12).
- **Where:** `raycrafter/core/ideal_lens_path.py` (the whole module), used once, in
  `core/wavefront.py`, `trace_wavefronts`. It corrects the traced rays' optical paths; it does
  not change Optiland.
- **Problem (0.6.3, still 0.7.0):** the path added at an ideal lens is right only for the light from or to the
  on-axis point one focal length away: evaluation issue 3. RayCrafter adds the path that follows
  from the bending (the line integral of the change in direction cosines; Zemax's OPD mode 1,
  matched to 0.02 waves on its per-ray OPD of telescopes, #217; with a polynomial of converged degree, #233: on an F/0.6 lens behind an aberrated singlet 0.0001 waves on axis, 0.03 and 0.24 at 5 and 10 deg, where the line it integrates along matters; Zemax's own lens-plane numbers (run 5) confirm the bending and the gradient; Zemax's own rule is known and not copied, #510) in place of Optiland's.
- **In a medium (#188):** Optiland bends rays at an ideal lens with the media's indices, but
  still adds the path for air, f - sqrt(h^2 + f^2), so its wavefront is wrong even on the axis
  (an ideal f = 100 mm lens focusing into water: MTF 0.002 at half the cutoff, against 0.39 from
  `FFTMTF`, which RayCrafter no longer uses for the MTF tab).
  `path_correction` allows for the indices. Tracked in
  [evaluation#51](https://github.com/raycrafter-optical-design/evaluation/issues/51)
  (proposed as a comment on #1248, for Rob to post).
- **Decentred (#252):** a tolerancing build may move an ideal lens across the axis (its
  surface's `cs.x`, `cs.y`); `path_correction` measures the ray from the lens's own centre. No
  new Optiland problem: it is the same workaround, kept right for a moved lens.
- **Upstream status:** open, issue
  [#1248](https://github.com/optiland/optiland/issues/1248), taken by the maintainer; our
  proposed fix posted there 2026-11-29.
- **Remove when:** a release fixes it: `test_optiland_still_needs_the_workaround`
  (`tests/test_unit/test_ideal_lens_path.py`) then fails.


### A glass name is taken for the nearest name, and some glasses differ from Zemax's
- **Tracked in:** [raycrafter#213](https://github.com/raycrafter-optical-design/raycrafter/issues/213)
  and [#216](https://github.com/raycrafter-optical-design/raycrafter/issues/216).
- **Where:** `raycrafter/core/glass_catalogues.py` (resolver and `_CatalogueGlass`),
  `raycrafter/core/material_data/zemax_glass/*.json` (made by `scripts/make_zemax_glass_data.py`),
  `optic_builder._load_glass`.
- **Problem (0.6.3, still 0.7.0):** `Material(name)` takes the nearest name when there is no
  exact one (SF3 becomes LASF35, n_d 2.02 for 1.74; SK55 n_d 1.589 for Schott's 1.620), and its
  database lacks many old Schott, Sumita and Hoya names. (0.7.0 fixed its B270, which was a table
  of eight indices to four digits, evaluation#80.) Optiland's own ZMX reader looks names up
  exactly from 0.7.0, but lacks many glasses: see "Zemax reader: glasses Optiland lacks,
  pickups and fixed semi-diameters".
- **Workaround:** glasses are found by exact name in the catalogues a file lists (`GCAT`), as
  Zemax does, and refused when no catalogue has the name. Data are Optiland's database where its
  entry equals Zemax's (to 1e-9, checked), else Zemax's AGF coefficients shipped by RayCrafter
  (AGF formulas 1 and 2 as refractiveindex.info formulas 3 and 2). The material is a `Material`
  subclass built without Optiland's search, so the ZMX writer still names the glass.
- **Upstream status:** not reported (draft for Rob in the handoff of #216).
- **Remove when:** a release uses exact names and a refusal, and has Zemax's data;
  `test_optiland_still_needs_the_glass_lookup_workaround` then fails.


### Glass tables with a row twice or out of its place
- **Tracked in:** this entry only (no upstream report).
- **Where:** `raycrafter/core/glass_catalogues.py`, `rows_in_order`, for every catalogue glass.
- **Problem (0.7.1):** a table whose wavelengths do not increase is refused when the glass is asked
  for its n or k ("Sample wavelengths must remain distinct and increasing"), and ten glasses of
  Optiland's own database have one: k of L-BAL35P, NICF-A, -U, -V and NIFS-A, -S, -U, -V (the row at
  0.37 um twice) and n of LZOS's CTK8 and OF1 (one row out of its place).
- **Workaround:** a repeated row is dropped and the rows are sorted. A table with two values at one
  wavelength is left as it is, and so refused (VC78_MOLD, RayCrafter's own data, #535).
- **Upstream status:** not reported.
- **Remove when:** a release reads these tables: `test_optiland_still_needs_the_glass_table_workaround`
  (`tests/test_unit/test_glass_names.py`) then fails.


### A shared glass's index cache grows without limit
- **Tracked in:** this entry only (no upstream report; not evaluation#13, which was the slow lookup).
- **Where:** `raycrafter/core/optic_builder.py`, `glass`.
- **Problem (0.7.1):** a material remembers its index for every set of wavelengths it is asked for,
  with no limit and no public way to empty it. RayCrafter shares one material per glass between all
  systems (the ZMX export knows a surface's glass by that: `zmx_media.named_model_glasses`), so it
  would grow for as long as wavelengths are changed. Only model glasses and media are concerned:
  Optiland caches nothing for our catalogue glasses, a subclass with no `_cache_state` of its own.
- **Workaround:** the private `_n_cache` and `_k_cache` are replaced by empty ones now and then
  (not cleared: another thread may be tracing with the material, #519).
- **Remove when:** a release bounds the cache or offers a public way to empty it.


### Adding a surface links every earlier one again (speed only)
- **Tracked in:** this entry only (no upstream report).
- **Where:** `raycrafter/core/optic_builder.py`, `_linking_only_the_newest`, round the surfaces `build_optic` adds.
- **Problem (0.7.1):** `SurfaceGroup.add` calls `_update_surface_links`, which sets `previous_surface` of
  every surface there is, so building a system takes a time that grows with the square of its surfaces:
  6.8 ms for 120 surfaces, of which 4 ms are this.
- **Workaround:** the private `_update_surface_links` is replaced on the instance, while the design is
  built, by one that links only the surface just added (they are always added at the end).
- **Remove when:** a release links only what changed. Then delete it;
  `test_a_design_is_built_with_each_surface_linked_once` (`tests/test_unit/test_compiled_trace.py`)
  still has to pass.


### A missing k is printed to standard output
- **Tracked in:** [evaluation#14](https://github.com/raycrafter-optical-design/evaluation/issues/14).
- **Where:** `raycrafter/core/glass_catalogues.py`, `silence_missing_absorption`, used for every glass
  RayCrafter makes: the bench's (`optic_builder.glass`) and those a ZMX file is read with (`material_of`).
- **Problem (0.7.1):** asking a material without absorption data for `k`, as every trace does, prints
  a warning to standard output, which the MCP server talks to agents on: evaluation issue 11.
- **Workaround:** the private `_k_warning_printed` is set, so the warning counts as already printed.
- **Not a workaround:** what data a glass has is asked publicly (`spectral_range`, `coefficients`).
- **Upstream status:** not filed yet; the issue and pull request are ready in evaluation#14.
- **Remove when:** a release gives a Python warning instead; then ignore `OptilandMaterialWarning`
  where it is a nuisance.


### Zemax writer: semi-diameters, apodization
- **Tracked in:** [evaluation#18](https://github.com/raycrafter-optical-design/evaluation/issues/18).
- **Where:** `raycrafter/core/zmx_export.py`, which corrects the text `save_zemax_file` wrote;
  `raycrafter/core/zmx_fold_export.py`, which then inserts the fold mirrors (coordinate breaks
  and mirror surfaces), as Optiland's writer has no way to write a fold.
- **Problem (0.6.3, still 0.7.0 unless said):** each of these has its own function there.
  - `write_outside_sizes` (#145, not a fault of Optiland's: its lenses have one size): the glass's outside
    size as a fixed `MEMA`.
  - `fix_semi_diameters`: no `DIAM` for a surface with a physical aperture, and a bare
    `DIAM <value>` otherwise, which Zemax reads as automatic (evaluation issue 14, confirmed
    in Zemax). (0.6.3 also wrote a filled stop's diameter there; 0.7.0 writes its radius.)
  - `set_gaussian_apodization`: no apodization line (`GFAC`), whatever the optic's
    `apodization` (#140; OpticStudio reads the syntax written). The reader reads `GFAC` from
    0.7.0; `zmx_import_fields.apply_apodization` still reads it from the text (#199), as the
    import takes the beam itself.
- **Not a workaround:** `set_glass_catalogues`, in the same place, names the catalogues of
  RayCrafter's own glasses, which Optiland's writer cannot know (see "Zemax writer names no glass
  catalogue" under Retired).
- **Upstream status:** the missing `DIAM` flag is not filed (drafted for Rob). `GFAC` writing:
  not drafted.
- **Remove when:** per function, a release writes the same.


### Zemax writer: model glasses
- **Tracked in:** [evaluation#47](https://github.com/raycrafter-optical-design/evaluation/issues/47).
- **Where:** `raycrafter/core/zmx_export.py`, `write_model_glasses`.
- **Problem (0.6.3, still 0.7.0):** a glass known only by index and Abbe number is written as `GLAS MODEL`
  with numbers computed at the primary wavelength; Zemax writes `GLAS ___BLANK` with nd and Vd.
- **Upstream status:** `MODEL` still on `master` (2dfdd340, 2026-12-01). Not filed.
- **Remove when:** a release writes `___BLANK` with the material's own numbers.


### A ray that starts just beyond a sphere meets its far side (lens rims that overlap)
- **Tracked in:** [evaluation#87](https://github.com/raycrafter-optical-design/evaluation/issues/87)
  (raycrafter#226).
- **Where:** `raycrafter/core/optic_builder.py`, section "Optiland's sphere where lens rims
  overlap" (`_ConicNearestVertexPlane`, put on every sphere or conic lens surface by
  `_meet_overlapping_surfaces`).
- **Problem (0.6.3, still 0.7.0):** where a lens surface reaches past the vertex plane of the next one (rims
  that touch or overlap), a ray leaves it a little beyond the next surface. `StandardGeometry`
  accepts only a root ahead of the ray, so it takes the far side of the sphere and the ray is
  lost at the aperture; Zemax meets the point nearest the vertex plane, a short way back, and
  passes it (US08964096-2, 9 of 331 rays of the 16 degree field).
- **Upstream status:** not filed (draft in evaluation#87 for Rob). The code is the same on
  `master` (checked 2026-12-03).
- **Remove when:** a release takes the backward root there:
  `test_optiland_still_needs_the_overlapping_rims_workaround`
  (`tests/test_unit/test_overlapping_surfaces.py`) then fails.


### A steep ray meets a curved image at its rim
- **Tracked in:** [evaluation#87](https://github.com/raycrafter-optical-design/evaluation/issues/87),
  the same choice of crossing as the entry above, with both crossings ahead of the ray
  (found in the review of raycrafter#540).
- **Where:** `raycrafter/core/image_optiland.py` (`give_image_shape`), on every curved image.
- **Problem (0.7.1):** a ray more than 45 degrees from the axis that is aimed at the vertex of an
  image curved towards the lens crosses the vertex's half of the sphere twice, first close to
  the equator. `StandardGeometry` takes the first crossing unless the surface has an aperture that
  only the other is inside of, and an image has none. The ray lands a whole radius from the
  axis. Conics, aspheres and toroids, which start from the sphere, do the same.
- **Upstream status:** not filed. Not in the draft in evaluation#87 yet.
- **Remove when:** `test_optiland_still_takes_a_steep_ray_to_the_rim_of_a_curved_image`
  (`tests/test_unit/test_image_steep_rays.py`) fails.


## Waiting for a release

Gaps RayCrafter does not work around, but refuses (or, for speed, simply waits for).

### Zemax reader turns coordinate breaks in the wrong order (tests of OAP files only)
- **Tracked in:** [evaluation#202](https://github.com/raycrafter-optical-design/evaluation/issues/202);
  RayCrafter [#407](https://github.com/raycrafter-optical-design/raycrafter/issues/407).
- **Where:** no workaround in RayCrafter's code: its own ZMX import reads coordinate breaks
  itself. Only tests that read an exported off-axis parabola file with Optiland's own reader
  meet it; they use focusing OAPs turned by right angles only
  (`tests/test_unit/test_zmx_off_axis_mirror.py`). Collimating OAPs are checked by round trip.
- **Problem (0.6.3, still 0.7.0):** `ZemaxToOpticConverter._consume_coordinate_break` gives a break's tilts
  to `CoordinateSystem`, which turns by Rz.Ry.Rx; Zemax's order-0 break turns by Rx.Ry.Rz
  (confirmed in Zemax: evaluation `coordbrk_tilt_order`, to 6e-16). They differ for a break
  tilted about more than one axis: a collimating OAP gives NaN, a focusing OAP turned 45 deg
  misses its focus by 1.2e5 um. Our files are right: Zemax collimates `oap_collimating_90deg`
  to 5e-8 urad.
- **Upstream status:** not yet reported; the draft and a ~25-line fix (suggested as a PR) are
  in evaluation#202, for Rob to file. Same on Optiland `master` ba55d86a.
- **When released:** collimating and 45 deg OAPs may join those tests' native traces.


### A decentred first surface moves the entrance pupil with it (tests of OAP stop files only)
- **Tracked in:** RayCrafter [#406](https://github.com/raycrafter-optical-design/raycrafter/issues/406)
  (a note: no upstream report drafted, as Optiland documents it as intended).
- **Where:** no workaround in RayCrafter's code: its own ZMX import finds the pupil itself
  (`zmx_curved_mirror.pivot_at_zemax_pupil`). Only Optiland's native trace of a file with the stop
  on a decentred mirror meets it, which no test makes: such files are checked by round trip
  (`tests/test_unit/test_zmx_off_axis_mirror.py`).
- **Problem (0.6.3, still 0.7.0):** with the first physical surface decentred (an off-axis parabola's mirror,
  behind a COORDBRK that moves its vertex off the path, the stop on it, as Thorlabs' files and
  Save ZMX write it where the beams pivot in the parent's vertex plane), `SurfaceGroup._entry_frame`
  anchors the object-space axis at that vertex, so the beam is launched centred on the decentred
  stop. Zemax (ray aiming off) keeps the object-space axis and puts the paraxial pupil on it,
  ignoring the decentre. Reproduction: `load_zemax_file` of evaluation
  `designs/from_raycrafter/oap_stop_pivot_MPD129/oap_stop_pivot_MPD129.zmx` and an on-axis
  trace: the rays start at y -62.1 to -39.5 mm (centred on the vertex at -50.8), not -11.4 to
  11.4, and miss the face (a spot of about 54 mm; Zemax: a point). The docstring of
  `_entry_frame` says this is meant ("a decentered first vertex shifts the pupil line with it"),
  for a system moved off the z axis as a whole.
- **Upstream status:** not reported. A Zemax file differs from such a system: only the mirror is
  decentred. Rob may raise it as a question (an option to keep Zemax's object-space axis).
- **When changed:** a native-trace test of `oap_stop_pivot_MPD129` may join the OAP tests.


## Retired

### The Zemax writer silently loses non-round apertures
- **Retired 2026-12-25**, Optiland 0.7.0 and 0.7.1: the writer keeps rectangles and ellipses
  ([#954](https://github.com/optiland/optiland/pull/954)) and raises an error for an aperture it cannot
  write (ours: #1418, [PR #1419](https://github.com/optiland/optiland/pull/1419)). A rectangle in an
  Optiland JSON file is now read, as from a ZMX file
  (`test_a_rectangular_aperture_is_read_at_its_size`).
- **Tracked in:** RayCrafter [#479](https://github.com/raycrafter-optical-design/raycrafter/issues/479);
  [evaluation#218](https://github.com/raycrafter-optical-design/evaluation/issues/218) (entry 49
  of its `upstream/optiland_issues_found.md`).
- **Problem (0.6.3):** `save_zemax_file` wrote a rectangular aperture as a circle of radius
  `x_max`, and left out elliptical, polygon and combined apertures, with no error or warning.
- **What stays is RayCrafter's own:** a JSON file with an ellipse or another shape is refused
  (`optiland_json.READABLE_APERTURES`), as RayCrafter has no such aperture, and
  `take_off_own_outlines` (`optic_apertures.py`, #543) takes RayCrafter's own aperture classes off the
  system it exports, as it writes their lines itself.

### Paraxial trace ignores an asphere's r^2 term
- **Retired 2026-12-25**, Optiland 0.7.0 ([#1131](https://github.com/optiland/optiland/pull/1131)): the
  paraxial trace and the Seidel sums count the term. RayCrafter never worked around it.
- **Tracked in:** [evaluation#10](https://github.com/raycrafter-optical-design/evaluation/issues/10).
- **What stays is RayCrafter's own:** `prescription.unsupported_asphere_reason` refuses an r^2
  term on a curved base, because RayCrafter takes 1 / radius as the vertex curvature itself
  (`lens_support.py`, `prescription.py`, `seidel.py`). No catalogue lens has one; on a flat base the
  term is rewritten exactly as a parabola (`flat_base_as_parabola`: Edmund 68105-68156).

### Looking a glass up by name is slow
- **Retired 2026-12-25**, Optiland 0.7.0 ([#1250](https://github.com/optiland/optiland/issues/1250)):
  `Material("N-BK7")` takes 0.18 ms, not 4. RayCrafter no longer calls that lookup: it makes its
  catalogue glasses itself (`glass_catalogues`, 0.04 ms), and shares each one for reasons of its
  own (see "A shared glass's index cache grows without limit").
- **Tracked in:** [evaluation#13](https://github.com/raycrafter-optical-design/evaluation/issues/13).

### Zemax writer names no glass catalogue, and no `PARM 2` for an ideal lens
- **Retired 2026-12-22**, Optiland 0.7.0 ([#942](https://github.com/optiland/optiland/pull/942), and our
  [#1382](https://github.com/optiland/optiland/pull/1382)): `set_paraxial_opd_mode` and
  `optiland_json._name_glass_catalogues` are deleted.
- **Tracked in:** [evaluation#19](https://github.com/raycrafter-optical-design/evaluation/issues/19).
- **What stays is RayCrafter's own:** `zmx_export.set_glass_catalogues`. Optiland names the
  catalogue of a glass of its own database or an AGF file; RayCrafter's glasses are its own class,
  so it writes their `GCAT` line itself, with the catalogues old glass names need.

### Zemax reader takes the placeholder nd/vd for the glass's own
- **Retired 2026-12-25**, Optiland 0.7.1 (ours: [#1428](https://github.com/optiland/optiland/issues/1428),
  [PR #1429](https://github.com/optiland/optiland/pull/1429)): OpticStudio's placeholder (1.5, 40) counts
  as no data, so `BK7` is Schott's and a glass Optiland lacks is refused, not made n = 1.5.
- **Tracked in:** [evaluation#95](https://github.com/raycrafter-optical-design/evaluation/issues/95).
- **What stays is RayCrafter's own:** `with_glass_numbers` gives Optiland the numbers of glasses
  its database lacks (see "Zemax reader: glasses Optiland lacks, pickups and fixed semi-diameters").


### Zemax reader traces ignored surfaces
- **Retired 2026-12-22**, Optiland 0.7.0: the reader leaves them out. Nothing to remove: `zmx_unfold` drops them itself before Optiland reads the text, as it needs the file's surface numbers (#182).
- **Tracked in:** [evaluation#48](https://github.com/raycrafter-optical-design/evaluation/issues/48).
- **Where:** `raycrafter/core/zmx_unfold.py`, which drops them from the text (raycrafter#182).
- **Problem (0.6.3):** a surface Zemax is set to ignore (sixth number of `HIDE`, confirmed in
  OpticStudio) is traced.
- **Upstream status:** not tried on `master`. Not filed.
- **Remove when:** a release leaves such surfaces out; RayCrafter still needs the file's
  surface numbers then.

### Zemax reader ignores SCBD
- **Retired 2026-12-22**, Optiland 0.7.0: the reader reads `SCBD` (#1253). `refuse_surface_tilts` stays as RayCrafter's own check: the bench cannot hold a tilted or decentred surface (but a plate tilted and tilted back, #206), so the file is refused with the SCBD line named; it now also takes the plates' tilt lines out of the text Optiland reads, as Optiland would tilt them.
- **Temporary:** remove this patch once the upstream fix is released.
- **Tracked in:** [evaluation#23](https://github.com/raycrafter-optical-design/evaluation/issues/23).
- **Where:** `raycrafter/core/zmx_unfold.py`, `refuse_surface_tilts`, called by
  `zmx_import.load_zmx` for a file that needs no unfolding (RayCrafter#163).
- **Problem (0.6.3):** a surface tilted or decentred by `SCBD` is loaded straight, without a
  warning. We find it in the file text and refuse the file.
- **Upstream status:** open, issue [#1253](https://github.com/optiland/optiland/issues/1253).
- **Remove when:** a release reads `SCBD`. Delete `refuse_surface_tilts` and its pattern, and
  check with the tests of #163 in `test_zmx_unfold` that `zmx_import`'s own refusal of tilted
  surfaces (from Optiland's geometry) then catches such files, tilted and decentred. Folded
  files keep their check in `zmx_unfold`, which reads the text before Optiland does.

### Thin lens sends back a ray travelling towards -z (tests of folded files only)
- **Retired 2026-12-22**, Optiland 0.7.0: released (#1109). Nothing to remove; an ideal lens behind one mirror may now join the benches of `test_zmx_scanner.py` (not done).
- **Tracked in:** [evaluation#21](https://github.com/raycrafter-optical-design/evaluation/issues/21).
- **Where:** no workaround in RayCrafter's code: it never traces a folded system in Optiland.
  Only tests that read an exported folded file with Optiland's own reader meet it; they keep
  ideal (PARAXIAL) lenses behind an even number of mirrors (`tests/test_unit/test_zmx_scanner.py`).
- **Problem (0.6.3):** `ThinLensInteractionModel` reverses a ray travelling towards -z (behind an
  odd number of mirrors), so an ideal lens there traces wrongly (2.9 mm at the image in a plain
  fold test). The exported file is right: Zemax agrees with RayCrafter (`fold_SMOD45`, 4e-15 mm).
- **Upstream status:** fixed on `main` by PR [#1109](https://github.com/optiland/optiland/pull/1109),
  **not yet released**.
- **When released:** an ideal lens behind one mirror may join those tests' benches.

### Material index lookups and paraxial path rebuilds are slow (speed only)
- **Retired 2026-12-22**, Optiland 0.7.0: released (#938, #939, #951). `trace_fast` of the default ACT508-200-A bench: 2.09 ms (median 2.14), against 2.47 ms (2.53) on 0.6.3. 0.7.0 also has a compiled (Numba) trace for exact Optiland types only; RayCrafter's subclasses (`_ConicNearestVertexPlane` on every sphere, `_InclusiveRadial` apertures, `_QuietEvenAsphere`) keep every trace off it. With plain types the real trace of 64 rays takes 2.6 ms instead of 4.6 ms on the default bench (3.3 against 5.8 ms for AC254-100-A with LA1509-A): worth a RayCrafter issue.
- **Tracked in:** RayCrafter [#478](https://github.com/raycrafter-optical-design/raycrafter/issues/478)
  (a profile of a cage cube's cost per trace).
- **Where:** every trace: no workaround in RayCrafter.
- **Problem (0.6.3):** each lookup of n or k, even of a constant material such as air,
  fingerprints the material's state and builds a cache key from the wavelength array, at
  several times the cost of the index itself; and the paraxial path is rebuilt several times
  per trace. About 20 % of a trace (ACT508-200-A bench: 2.05 ms on 0.6.3, 1.65 ms on `master`
  275821c) and 40 % of a cage cube's added cost.
- **Upstream status:** reported in [#934](https://github.com/optiland/optiland/issues/934);
  fixed on `master` by PRs [#938](https://github.com/optiland/optiland/pull/938),
  [#939](https://github.com/optiland/optiland/pull/939) and
  [#951](https://github.com/optiland/optiland/pull/951), released in 0.7.0.
- **Cage cubes on 0.7.0** (#478, measured 2026-12-22 on a busy machine, so compare the shares): an
  empty C4W adds 0.49 of a bare ACT508-200-A trace (1.13 of 2.30 ms), against 0.61 on 0.6.3.

### A name in several catalogues gets a different glass on different machines
- **Retired 2026-12-22**, Optiland 0.7.0: the search sorts stably. Nothing to delete: RayCrafter no longer calls Optiland's search (#216), and takes the first catalogue in the file's GCAT order that has the exact name.
- **Tracked in:** [evaluation#60](https://github.com/raycrafter-optical-design/evaluation/issues/60).
- **Where:** `raycrafter/core/glass_catalogues.py` (`find_glass`, `_CatalogueGlass`), used by
  `optic_builder._load_glass`. Since #216 RayCrafter no longer calls Optiland's search at all, so
  the unstable sort is not reached; the entry stays for the upstream report.
- **Problem (0.6.3):** `Material(name)` sorts its candidates with pandas' default, unstable
  sort, so where several match equally (F2 is Schott's and CDGM's) the one taken depends on the
  machine. We take the first catalogue (Zemax's `GCAT` order) that has the exact name.
- **Upstream status:** fixed in 0.7.0 (`sort_values(..., kind="stable")` in
  `optiland/materials/_material_matching.py`). The entry stays only while RayCrafter's own
  resolver (the entry above) does: it is that resolver, not a workaround of its own.
- **Remove when:** with the entry above.

### SF5, SF10 and SF11 load the data of their N- successors
- **Retired 2026-12-22**, Optiland 0.7.0: `Material("SF5")` loads Schott's SF5 (n_d 1.672697, against Zemax's 1.672693, so RayCrafter still ships Zemax's data for it, as for any glass whose data differ: see "A glass name is taken for the nearest name"). Nothing to delete: the exact-name resolver and its data are that entry's. The reader's refusal of SF5 without an index (this entry's warning) is handled by `zmx_optiland_text`.
- **Tracked in:** [evaluation#16](https://github.com/raycrafter-optical-design/evaluation/issues/16).
- **Where:** `raycrafter/core/glass_catalogues.py` (exact names, Schott's old glasses shipped
  in `material_data/zemax_glass/SCHOTT.json`), see "A glass name is taken for the nearest name".
- **Problem (0.6.3):** `Material("SF5")` loads Schott's N-SF5, a different glass; SF10 and
  SF11 likewise: evaluation issue 17. We name the catalogue that holds the old glasses' data.
  Glasses Optiland loads from a ZMX file itself are not affected by this workaround; RayCrafter
  takes only their names from such a file.
- **Upstream status:** open, issue
  [#1261](https://github.com/optiland/optiland/issues/1261), fix in PR
  [#1262](https://github.com/optiland/optiland/pull/1262) (filed 2026-12-01). On
  `main` the reader raises on a file that names SF5 without giving its index, as Thorlabs'
  do, so the lens catalogue would fail to load: **do not upgrade to a release with that
  fault.**
- **Remove when:** a release loads the right data by name:
  `test_optiland_still_needs_the_glass_lookup_workaround` (`tests/test_unit/test_glass_names.py`)
  then fails.

### A toroid's ray intersection starts on the sphere of its y radius
- **Retired 2026-12-22**, Optiland 0.7.0: a ray that misses the seed sphere is seeded on the vertex plane (#935). `_SeededToroid` is deleted; `test_a_steep_rectangular_cylinder_passes_light_at_its_corners` passes with Optiland's toroid.
- **Tracked in:** RayCrafter [#365](https://github.com/raycrafter-optical-design/raycrafter/issues/365)
  (audit of 2026-12-20).
- **Where:** `raycrafter/core/cylinder_optiland.py`, `_SeededToroid` (module docstring, "Where a
  ray meets the face").
- **Problem (0.6.3):** `NewtonRaphsonGeometry._solve_distance_primal` seeds Newton's method with
  the ray's meeting point on the sphere of `geometry.radius` (`StandardGeometry.distance`). A ray
  further than `|radius|` from the axis misses that sphere, the seed is NaN, and the ray is lost,
  though a cylinder (flat in x) is defined there for `|y| < |radius|`. A 30 mm beam on LJ1075L1-A
  (R = 12.86 mm, 22 x 20 mm) at turn 0: 59.8 % through instead of 62.2 %.
- **Workaround:** rays whose distance is NaN are traced again with `radius` set to infinity for
  the call (the seed is the vertex plane), then `radius` is put back (the paraxial trace reads it).
- **Upstream status:** fixed on `master`, not released: a ray that misses the base conic is
  seeded on the vertex plane (`NewtonRaphsonGeometry._solve_distance_primal`, `no_seed`), from
  [#935](https://github.com/optiland/optiland/pull/935) (merged 2026-10-13). Checked 2026-12-20
  with a ray at (11, 8) mm on a cylinder of radius_y 12.86 mm: NaN on 0.6.3, the right
  distance on `master` 275821c. No report needed.
- **Remove when:** a release contains #935: then
  `test_cylinder_catalogue.py::test_a_steep_rectangular_cylinder_passes_light_at_its_corners`
  passes without `_SeededToroid` (give the face the plain toroid).

### Zemax TOROIDAL radius of rotation read and written wrongly
- **Retired 2026-12-22**, Optiland 0.7.0: the writer writes the radius of rotation as `PARM 1` and the reader reads it (checked: a toroid of radii -50 and -80 mm round trip). `zmx_toroid` stays as RayCrafter's own reading and writing of toroids (a cylinder turned by 90 degrees, cylinders read as RayCrafter's lens surfaces); only the "still needs" test is deleted.
- **Temporary:** remove this patch once the upstream fix is released.
- **Tracked in:** [evaluation#55](https://github.com/raycrafter-optical-design/evaluation/issues/55).
- **Where:** `raycrafter/core/zmx_toroid.py` (the whole module), used by `zmx_import.load_zmx`
  and `zmx_export.save_zmx` for a toroidal image surface (RayCrafter#191), by `save_zmx` for a
  cylindrical lens's faces (`write_lens_toroids`, RayCrafter#365), and by `load_zmx` for them
  (`take_out_lens_toroids`, RayCrafter#403: each read as a surface of revolution of its curve,
  then marked a cylinder).
- **Problem (0.6.3):** the writer puts 1 / radius in `PARM 1`, where Zemax has the radius, and
  the reader takes the radius from the wrong parameter.
- **Upstream status:** fixed by PR [#1181](https://github.com/optiland/optiland/pull/1181)
  (merged 2026-11-20), **not yet released**.
- **Remove when:** a release contains #1181: `test_optiland_still_needs_the_toroid_workaround`
  (`tests/test_unit/test_image_surface.py`) then fails. Delete the module, take both radii from
  Optiland's `ToroidalGeometry` (image and lens faces), and check with the toroid tests there
  and the cylinder round trips (`tests/test_unit/test_cylinder_files.py`).

### Zemax writer leaves out small aspheric coefficients
- **Retired 2026-12-22**, Optiland 0.7.0: the writer writes every non-zero `PARM` to 17 digits; `write_aspheric_coefficients` is deleted (`test_an_exported_asphere_loads_back_as_the_same_lens` checks every term, to 1e-15).
- **Tracked in:** [evaluation#9](https://github.com/raycrafter-optical-design/evaluation/issues/9).
- **Where:** `raycrafter/core/zmx_export.py`, `write_aspheric_coefficients`.
- **Problem (0.6.3):** the writer omits a `PARM` of 1e-16 or less in size. High-order
  coefficients are often smaller: on Thorlabs AL7560 those left out add 0.3 mm of sag at the
  rim.
- **Upstream status:** filed 2026-12-14 as
  [optiland#1356](https://github.com/optiland/optiland/issues/1356), with our fix in
  [PR #1358](https://github.com/optiland/optiland/pull/1358) (open).
- **Remove when:** a release writes every non-zero `PARM`:
  `test_optiland_still_needs_the_coefficient_workaround` (`tests/test_unit/test_aspheres.py`)
  then fails.

### A ray that cannot be placed on an even asphere counts as transmitted
- **Retired 2026-12-22**, Optiland 0.7.0: the iteration drops a ray it cannot place on the surface and stops iterating rays that have missed. `_CheckedEvenAsphere` (and its two passes) is deleted: `trace_fast` with 30 mm beams to 24 deg takes 27 ms (ACL2520U-A) and 43 ms (Edmund 85301), against 48 and 123 ms on 0.6.3 with the workaround (16 and 26 ms with it on 0.7.0, not worth keeping a copy of Optiland's iteration). A NumPy warning for the rays that miss is left: see "An even asphere warns of the rays that miss it".
- **Tracked in:** [evaluation#8](https://github.com/raycrafter-optical-design/evaluation/issues/8).
- **Where:** `raycrafter/core/optic_builder.py`, section "Optiland's even asphere"
  (`_CheckedEvenAsphere`), put on every surface with aspheric terms.
- **Problem (0.6.3):** the Newton-Raphson solve keeps its last guess for a ray that does not
  converge. The ray refracts there, off the surface by up to hundreds of mm, and keeps its
  intensity. Seen for tilted rays on Thorlabs aspheres; none for rays parallel to the axis.
  It also iterates every ray until all have arrived, so a ray that misses keeps the whole trace
  going to the 100th step (raycrafter#161). `_CheckedEvenAsphere.distance` iterates all rays 12
  steps, then, with all 100, only the rays still on their way (those that have become NaN have
  missed and stay NaN): the same answer for every ray, and `trace_fast` with 30 mm beams to
  24 deg goes from 147 to 91 ms (ACL2520U-A) and from 726 to 213 ms (Edmund 85301).
- **Upstream status:** fixed on Optiland `main`, **not yet released** (checked 2026-12-01): PR
  [#1192](https://github.com/optiland/optiland/pull/1192), which also stops a missed ray
  holding the others in the loop.
- **Remove when:** a release contains #1192:
  `test_optiland_still_needs_the_asphere_intersection_workaround`
  (`tests/test_unit/test_aspheres.py`) then fails.

### Seidel sums ignore an even asphere's r^4 term
- **Retired 2026-12-22**, Optiland 0.7.0: Optiland's `third_order` counts the r^4 term (its own `_quartic_coefficient`, which also leaves out the odd asphere); `_asphere_terms` and RayCrafter's `_quartic_coefficient` are deleted, and Zemax's tables still match (`test_seidel.py`).
- **Tracked in:** [evaluation#91](https://github.com/raycrafter-optical-design/evaluation/issues/91);
  RayCrafter [#237](https://github.com/raycrafter-optical-design/raycrafter/issues/237).
- **Where:** `raycrafter/core/seidel.py` (`_asphere_terms`, `_quartic_coefficient`).
- **Problem (0.6.3, same on `main` cd0a7569):** `ThirdOrderAberrations._get_conic_term` uses only
  the conic constant of an even asphere, so S1, S2, S3 and S5 miss the whole r^4 term.
- **Workaround:** we add 8 A4 (n' - n) h^p hbar^q to those four sums (the conic term with
  K C^3 -> K C^3 + 8 A4), checked against Zemax's Seidel table on the evaluation's asphere designs.
- **Upstream status:** patch in the evaluation (`upstream/patches/seidel_asphere_terms.*.patch`),
  not filed by us yet.
- **Remove when:** a release counts A4 itself; then `_asphere_terms` would double-count, and
  `test_an_asphere_matches_zemaxs_seidel_table_surface_by_surface` (`test_seidel.py`) fails.

### Zemax reader halves a floating stop
- **Retired 2026-12-22**, Optiland 0.7.0: the reader takes the stop's `DIAM` as a
  semi-diameter; the doubling in `zmx_import._read_optic` is deleted.
- **Tracked in:** [evaluation#17](https://github.com/raycrafter-optical-design/evaluation/issues/17).
- **Where:** `raycrafter/core/zmx_import.py`, `_read_optic`.
- **Problem (0.6.3):** with the aperture set by the stop's size (`FLOA`), the reader takes the
  stop's `DIAM`, a semi-diameter, as its diameter: evaluation issue 16. The writer has the
  matching mistake, which `c.zmx_export.fix_semi_diameters` corrects.
- **Upstream status:** reader and writer are fixed on Optiland `main`, **not yet released**
  (checked 2026-12-01).
- **Remove when:** a release contains the fix. Delete the doubling at the same upgrade, or the
  stop comes out twice as wide (`test_zmx_export.py` then fails).

### FFT MTF with a pupil that is partly blocked or cannot be traced
- **Retired 2026-12-02**, #174: RayCrafter no longer uses Optiland's `FFTMTF`; not fixed
  upstream. The MTF tab is computed from RayCrafter's own wavefronts (`core/mtf.py`), which
  have none of these faults; the shrunk pupil, the caught `ValueError`s (`UNTRACEABLE_RAY_ERRORS`)
  and `_optic_for_mtf` are deleted. The MTF part of "Ideal-lens OPD error off axis" (the MTF
  of a design with ideal lenses, in air or beside a medium) went with it.
- **Tracked in:** [evaluation#15](https://github.com/raycrafter-optical-design/evaluation/issues/15).
- **Upstream status:** open, issue
  [#1258](https://github.com/optiland/optiland/issues/1258): `FFTMTF` takes the cutoff of the
  whole pupil when the rays through its edge are blocked.
