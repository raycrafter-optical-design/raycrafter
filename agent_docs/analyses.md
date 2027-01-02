# analyses: what is computed from a traced design

## Scope
`c.analysis` `c.transmitted_beam` `c.trace_agreement` `c.spots` `c.mtf` `c.mtf_points` `c.mtf_pupil` `c.geometric_mtf` `c.distortion` `c.field_sweep` `c.collimation` `c.focal_rays` `c.overlays`
`c.glass_path` `c.transmission` `c.face_reflection` `c.ray_losses` `c.polarisation` `c.light_on_target` `c.source_power` `c.dispersion` `c.vignetting` `c.clear_aperture` `c.wavefront` `c.pupil_wave` `c.reference_sphere` `c.summed_sphere` `c.wavefront_results` `c.own_focus` `c.focal_bow` `c.scan_map` `c.scanned_judge` `c.error_sources` `c.thin_lens_note` `c.far_field` `c.strehl_bound` `c.rim_diffraction` `c.ideal_lens_path` `c.sine_lens`
`c.polychromatic` `c.beam_crossing` `c.image_simulation` `c.image_shadows` `c.focus_curves` `c.availability` `c.design_summary` `c.light_guide_image`
`c.pupil_fit` `c.rim_quadrature` `c.pupil_quadrature` `c.cut_pupil_quadrature` `c.best_focus` `c.spot_pupil` `c.shadow_quadrature` `c.pupil_grid_map` `c.light_cut_policy` `c.seidel` `c.seidel_chief_ray` `c.wavefront_map` `c.zernike`
`c.encircled_energy` `c.telecentricity` `c.pupil_density` `c.footprint_diagram` `c.alignment_card` `c.height_colours`
`c.tangent_plane` `c.star_field` `c.star_test` `c.vane_shares` `c.ray_fan_vanes` `c.cylinder_wavefront` `c.light_sheet` `c.two_photon` `c.two_photon_light` `c.two_photon_images` `c.two_photon_samples` `c.stopped_rays` `c.axial_focus`
`c.eyepiece_view` `c.sky_picture` `c.eyepiece_sky` `c.seeing` `c.double_stars` `c.jupiter`
  `c.jupiter_view` `raycrafter.red_spot_fetch`.
Tests: unit `test_fresh_aiming` `test_face_reflection` `test_ray_losses` `test_black_box_transmission` `test_spot_weights` `test_pupil_fit` `test_physics` `test_fast_trace` `test_distortion` `test_field_sweep`
`test_back_aperture` `test_collimation` `test_focal_rays` `test_overlays` `test_glass` `test_vignetting` `test_clear_aperture` `test_wavefront`
`test_ray_fan_edges` `test_ray_fan_zemax_window` `test_obstruction_analyses` `test_ideal_lens_path` `test_media_analyses` `test_polychromatic` `test_beam_crossing` `test_image_simulation` `test_image_shadows`
`test_availability` `test_mtf` `test_mtf_frequencies` `test_mtf_points` `test_geometric_mtf` `test_strehl_bound` `test_far_field` `test_rim_diffraction` `test_fold_mirror_analyses` `test_field_curvature` `test_seidel` `test_seidel_chief_ray` `test_seidel_ideal_lens` `test_scan_analyses`
`test_wavefront_map` `test_zernike` `test_cylinder_wavefront` `test_wavefront_edge_rays` `test_rim_quadrature` `test_pupil_quadrature` `test_sweep_strehl` `test_cut_pupil_quadrature` `test_shadow_quadrature` `test_encircled_energy` `test_telecentricity` `test_psf_cut_beam` `test_cut_beam_airy_radius` `test_pupil_density` `test_footprint_diagram` `test_alignment_card` `test_height_colours` `test_star_pictures` `test_vane_shares` `test_ray_fan_vanes` `test_eyepiece_view` `test_seeing` `test_tangent_plane`; gui `test_report_3d` (distortion in the field of view and beside the field curvature), `test_availability`, `test_mtf_views`. A new analysis needs a check against a known value (CLAUDE.md).

## Map
- `c.analysis`: result dataclasses (`RayPaths` `SystemSummary` `FNumberResult`
  `DetectorLight` `FastTrace` `RayFanResult`; its `pupil` / `sagittal_pupil` are the window of the pupil a beam's vignetting factors
choose, as Zemax's plot, else -1 to 1) and
  functions of an OS: `trace_fast` (fast path: every fld's spot + SV rays
  (`OS.rays_per_field` of them) + summary and open-aperture sizes in one trace; with a ray
  count, each fld's light at the detector too), `compute_detector`,
  `compute_ray_fan` (against the chief ray even where an aperture blocks it; rays outside the image's clear opening left out, as in Zemax's fan, #228; over a scanner's face with an outline both fans, and the OPD's, end at its edge, shown as 1: `scanners.fan_across_light`, #532), `compute_f_number`,
  `transmitted`, `stop_clipped_by` (what cuts
  the on-axis light before the stop), `open_aperture_diameter_mm`.
- `c.transmitted_beam`: how much of the on-axis beam gets through, for `compute_f_number`:
  `probe_transmitted_beam` -> `BeamProbe` (widest, equal-area and launched diameter). One line of rays
  where every edge is round, else `_Spokes` (a mirror or rectangle that ends the light elsewhere than without it, `_ends_elsewhere`; any cut with a tilted plate on the bench); where the light is cut, `_Lines.edges` sends small batches
  between the last ray through and the next one, to `EDGE_PRECISION` (1e-5 of the beam's radius); an uncut beam costs
  no more rays. `transmitted_beam_diameter` is the widest.
- `c.spots`: `SpotResult` and its measures: `spot_from_rays`, the refits of cut spots
  (`refit_sparse_spots`, drag route `quickly_refit_spots`), `rms_through_focus`, `airy_radius`,
  `airy_ring`, `single_airy_radius`.
- `c.spot_pupil` (#170): a spot's rays, `spot_pupil` -> `SpotPupil`: the drawn hexapolar
  ones (`SPOT_RINGS` = 6 by default, 127; `spot_pupil(rings)` for another count, e.g. 10 = 331 as Zemax;
  `Bench.spots(rings=)`, `trace_fast(spot_rings=)`; ring r has 6r points from angle 0, area 0) then Gauss-Legendre rings in r^2 (`quadrature_pupil`, 126),
  which alone give centroid, RMS and focus; `SpotPupil.weights` = brightness x area.
- `c.shadow_quadrature` (#410, #412): a spot's measuring rays where rims or obstructions cut its
  light. `c.grid_trace`: `grid_pupil` (6 Gauss rings in r^2 x 36 spokes) is launched with each fld (`trace_fast`,
  or `trace_grids`) and traced within `apertures_seen_through` (every aperture's `clip` swapped
  for a recorder: rays go on through rims and obstructions, their local x, y at each kept as
  `Crossing`s) -> `GridTrace`. A grid ray missing a surface (beyond a rim) -> `complete_grids`
  retraces over the disc inside the rings all through. `c.shadow_quadrature.shadow_rays` (edges found by
  `c.pupil_light.Light`) -> `ShadowRays`: spokes
  from the pupil's middle (or the light's centroid if >= `OFF_MIDDLE` off it), edges where
  interpolated crossings leave an aperture (samples + bisection; along each spoke the grid is
  interpolated only at 17 Chebyshev points), corners where the edges' sequence changes between
  spokes (Gauss-Legendre spokes between corners), 6 Gauss points in r^2 on each lit stretch,
  vanes taken off by `c.pupil_light.Light.vane_points` (#414: `VANE_LINES` Gauss lines along each vane in its
  own plane, pupil points by Newton through the interpolation, lit stretches by bisection,
  negative shares, so `SpotResult.weight` can be < 0); then the rays laid out are traced
  (`_traced_at`, within `apertures_seen_through`) for their image positions and slopes: not
  interpolated, as grid rays past a rim can go far astray and bend the polynomial inside the
  light too (#430: 1.2 mm off, RMS 25 % large). None (light past a shrunk grid's disc, none
  lit, a vane's pupil points not found, drawn rays through not between the counts expected,
  a ray laid out missing a surface)
  -> the plain grid (below; with obstructions and no shaped lens, the pattern or the fitted
  pattern stays, as vanes are narrower than its cells), else the fitted pattern's rays. `spots.refit_sparse_spots` swaps
  them in (`measured_spot`) for cut spots and any with obstructions; `SpotResult.measured_by`
  says which rays measured it (`PATTERN`, `LIT_PUPIL`, `PLAIN_GRID`, `POLAR_GRID`, `FITTED_PATTERN`; tests). Shadow rays whose
  weighted moments are not those of light (`shadow_quadrature._moments_are_light`: wide vanes, whose shares
  do not add up, #423 review) are not kept: `spots._plain_grid_spot` measures it on a plain grid over the
  light box (`PLAIN_GRID_SAMPLES`), within 0.4 % of dense traces. Any cut spot with no shadow rays
  (an edge from total internal reflection, not a rim; a cylinder's slab |y| < R the grid's disc may
  miss) is measured on the plain grid too (#365, #474: the fitted pattern read 2 % small on a steep
  PCX, 6 % on the NA 0.59 light guide, 17 % on a rectangular cylinder; the grid is within 0.2 % of an
  independent trace, 1 % off axis). It shares the fitted pattern's light box and chief ray
  (`pupil_fit.FoundLight`): about 0.7 s more per such spot on an Olympus objective, settled only. Except
  where a rim cuts only a sliver of the pupil (#568): a drawn ray is stopped, no quadrature ray (of the
  spot's 126) and no obstruction, so the lit pupil's grid sees no cut (`Light.agrees_with_drawn` fails). Its staircase
  would lose 0.16 % of the area (RMS 0.1 to 0.36 % low), so `spots._polar_grid_spot` measures it
  (`POLAR_GRID`): 24 rings x 72 spokes of `c.pupil_quadrature.polar_nodes` over the whole pupil, no box
  search, 1728 rays against the grid's 3300, as quick; within 0.01 % of a converged sum (a slot
  3e-3 of the radius deep: 0.0097 %; the lit pupil's grid sees one 6e-3 deep). Within 0.03 % of
  dense traces (rims: the pupil fit was up to 3 % off), 1e-5 of closed forms. Not used by
  `c.gap_optimisation`, `c.collimation`, `c.distortion`, `c.key_planes`, `c.beam_crossing`
  (own patterns: their sums still drop blocked rays).
  `SpotResult.x`/`y` are the drawn rays; `position_*`, `slope_*`, `weight` all, `drawn` marks.
- `c.light_cut_policy` (Rob 261216): within `quick_light_cuts` (a ContextVar, so per thread; the
  window's redraws, slow plots and panes) a spot with >= `QUICK_THROUGH_SHARE` (0.9) of its drawn
  rays through and no obstruction keeps its pattern (`spots.refit_sparse_spots`; RMS within
  1.4 % on every cut field of the evaluation designs); `spots.has_kept_patterns` says one was.
  The report (own process), `Bench`, MCP: default, exact. `g.exact_spots` measures them exactly later.
- `c.trace_agreement`: `rays_agree`, `spots_agree`: whether two `FastTrace`s of one design show the same (what the
  fresh aim after an edit is compared with, `g.exact_spots`).
- `c.pupil_grid_map`: interpolation through `c.grid_trace`'s grid (`SPOKES` x `GRID_RINGS`):
  `values_at` (along diameters, then round by `angle_basis`), `values_on_spokes`, `values_along_spokes`;
  `chebyshev_nodes` / `chebyshev_basis` (`ALONG_NODES`) carry values along a line.
- `c.rim_quadrature`: `lit_triangles` -> `LitTriangles`: the lit part of a lattice cut by a rim as
  triangles with the crossings found on the lattice sides (#261; no ray tracing in it: `locate` is given).
- `c.pupil_fit`: `trace_fitted` -> `FittedTrace`: a pattern squeezed into the part of the pupil
  that gets through, found by two probe grids (#129) and a finer patch at each side of the box,
  to within about 0.5% of its radius (#197); one `ChiefMemory` per field, so its chief ray is solved once (#293). `cut_only_inside_oap_stop` (drag only): fields cut only by an OAP stop's rim inside its filled disc keep the pattern (#406). `spots.refit_sparse_spots` uses it for
  the drawn rays of spots with any drawn ray stopped (their measuring rays: `c.shadow_quadrature`, unless it fails), `spots.pattern_is_cut` (#4; fast trace, `trace_spot`,
  `c.polychromatic`, `c.field_sweep`, `c.focal_rays`), and `c.collimation` likewise. Gap
  optimisation still fits only below `MIN_SPOT_RAYS` (19) drawn rays.
  `find_light_box` -> `LightBox` is the probe alone: `c.wavefront` lays its grid over it (#174).
  `SpotResult.pattern_rays_through` counts the whole-beam pattern: use it to ask what is cut off.
- `c.axial_focus` (#605): `axial_focus(state)` -> `AxialFocus` (z, Strehl ratio, NA, two-photon length, light through) of
  the first beam, on the axis, from one fan of 1D rays and no search by re-tracing: about 25 ms with the build of the
  bench. For instruments whose numbers change as a slider moves. Below `LEAST_STREHL` there is no one focus: z is where
  half the light has crossed the axis, the length NaN. Within 0.01 of `compute_psf` on benches (test).
- `c.two_photon` (#595): the full widths of the squared intensity at a focus in x, y, z, for light over
  700 nm, and the signal. `c.two_photon_light`: `lights_at_focus` traces each field to its own focus
  (`evaluation_plane.cut_off`; right behind a cover glass is allowed, nearer than the image plane may
  be put) and gives a `FocusedLight`, the pupil wave as plane waves with vector fields (Richards-Wolf;
  Jones from `polarisation.jones_at_the_end`), z along its middle; `without_aberrations` is the same
  light in step ("best"). `filled_width_um`: `stated_numerical_aperture(state)` (a black box's
  `whitebox.BOX_NUMERICAL_APERTURE`, a patent objective's, `cousa.NUMERICAL_APERTURE`; only with its sample
  side to the image) evenly filled, `evenly_filled_light`. `width_rows` is the table of all, for the panel,
  the figure and `spot_text`. `_collar_note`: a box's collar is fixed, `c.correction_collar`'s can be turned, and the
  note says so where the glass and water differ from its mark and the spot suffers. Where nothing but an ideal lens makes the cone its rays get an objective's
  directions (`by_sine_condition`): the NA then differs from the other plots', and `included` says so.
  `_light_with_enough_points`: the further from the focus the sums go, the more rings and spokes, else
  false light; a spot over `LARGEST_SPOT_RMS` is refused. `_brightest_point`, `_widths_mm` on three
  lines, `_whole_signal` over the volume (1 %). `prepare_*` trace (Optiland), `finish_*` sum (numpy:
  ~0.05 to 0.3 s; a scan 0.3 to 3 s); `FocusedLight.should_stop` is asked before each plane. Shown:
  `g.two_photon_panel`, `r.two_photon_figures`, `get_two_photon_spot`, `Bench.two_photon_spot`,
  `Bench.two_photon_scan`. `fill_text`: the light's NA over the stated one, and the light clipped. Tests: `test_two_photon`, `test_two_photon_panel`.
- `c.two_photon_images` (#649): what a scan does to the image of three invented samples: `compute_two_photon_images(state)` ->
  `TwoPhotonImages`, brightness (mean signal over the structures in focus) at 5 x 5 scan points and pictures at 3 x 3, each
  at its own brightest point, whatever `ignore_field_curvature` says. Brightness = sum of the spot (`SpotVolume`, squared
  intensity in voxels) times the sample's correlation with its own structures (`PreparedSample.look`), so no image is needed;
  light beyond `volume_half_length_mm`, or half a block off, meets the sample's mean. `strehl` here is the peak over the same
  light's without aberrations. `images_fingerprint`: what must be the same for a kept result. `falling_line`, `values_between`:
  the report's graph and maps. 10 to 20 s, 600 to 800 MB with the program itself; report only (`r.two_photon_images_report`).
  Planes beyond half the deepest block are only summed (`SpotVolume.keep_um`), and a focus over `LONGEST_SPOT_UM` has no images: a bare scan lens's is mm long, which took minutes.
  `c.two_photon_samples`: `CELLS`, `DENDRITES`, `AXONS` (`SampleKind`) as `Shape`s in um, written into voxels by
  `make_sample`. A block repeats (no wrap-round error in the FFTs); its sides are multiples of `BLOCK_UNIT_UM`.
  `pictures_at_um`: nine different pieces, each within some % of the block's mean brightness in sharp and in blurred light: pick
  anew if the seed, a count or a shape changes (`test_the_pictures_agree_with_the_map`). Cells: a dim nucleus (`Shape.replaces`) in a bright rim. `Sample.background` (neuropil's glow, specks, first dendrites, shadows of unlabelled cells and capillaries) is in the pictures, not in the brightness. Tests: `test_two_photon_images`.
- `c.light_sheet` (#439): a line focus's profile across its thin direction along z, from diffraction:
  `thin_direction` (the section whose fan narrows behind the last element, the other not; else
  `NO_LINE_FOCUS_REASON`), a 1D fan through the pupil's centre; the wave on the plane at the
  last element's back from the rays (`_Fan.on_start_plane`: phase from the eikonal T = P - n s.r,
  amplitude from how densely they cross it x beam profile, trapezoid weights), carried on by the
  exact 2D Rayleigh-Sommerfeld kernel (z/r) exp(iknr)/sqrt(r) (`_intensity`, in place: the slow
  step). Not Debye's plane-wave sum: it misses the beam edges' diffraction, 0.035 of the peak out
  away from the waist on `cylinder_pcx`, and puts the waist at the paraxial focus (no focal
  shift). `_Fan.lit` drops dark end rays (a Gaussian's, < `DARK_SHARE`); `_Fan.finer` splits each traced
  interval where neighbouring phases change by > pi/4 or step by > pi/2 whole (else aliasing: a
  ghost sheet); new rays in a gap of stopped rays are dark. Points across: 401, or more so that
  they are <= 0.5 lambda/NA apart (`_offsets`); summed in chunks (`CHUNK_SIZE`). FWHM and 1/e^2
  between the outermost crossings (`full_width`: out of focus the fringes dip below half); in the
  search `_widths` looks closely about the 3 highest maxima and between the points either side of
  each crossing (a wide aberrated window: 1.2% narrow at NA 0.19, NaN where the peak fell between
  points). No plane before the last element is searched (NaN: a sheet thin back to the lens is
  "longer than shown"). Waist (`minimize_scalar`),
  length = FWHM within sqrt(2) (`brentq` on fresh profiles); widths given over 3 lengths. Tests:
  sinc^2 0.443 lambda/NA and the paraxial integral's length 1.756 lambda/NA^2 (0.2%, 0.3%), the
  waist's focal shift (a perfect converging slit wave's), underfilled Gaussian with its focal shift
  (w0 = w/sqrt(1+N^2)), and a hand trace + exact integral of the PCX at NA 0.1 and 0.19 (profile
  0.005, waist 0.3%). Zemax: POP in evaluation (`light_sheet` step of `cylinder_pcx`). Shown in the PSF tab at a line focus (`g.light_sheet_plot`), the report's
  PSF card, `get_light_sheet`, `Bench.light_sheet`. `prepare_light_sheet` traces (~3 ms, Optiland);
  `finish_light_sheet(plan, should_stop)` sums (plain numpy: ~0.4 s, ~3 s at NA 0.19 with
  spherical aberration; ~1 min for a flat-first PCX at NA 0.2), so the GUI runs it on a `QThread`.
- `c.cylinder_wavefront` (#400): the wavefront analyses with a cylindrical lens. Reference as
  always (sphere on the chief ray's image, radius = the y-z section's exit pupil distance, as
  Zemax's paraxial data). `_trace_lights` lays the pupil on the reference sphere
  (`PupilWave.laid_on_sphere`: `cosine_l`/`cosine_m` are the wavelets', since behind a lone
  cylinder every ray has one cosine along x), so tilt, `focus_parabola` (the sphere's radius
  moving with the plane) and the MTF's pupil follow the sphere; `focus_ratio` across the
  narrowest direction (`narrowest_ratio`: a line focus is an image). MTF: `QuadraticPart`
  (defocus and astigmatism put back exactly, the rest interpolated), `_is_sampled` asks
  `largest_phase_curvature_waves` (rows, columns, diagonals) <= `LARGEST_PHASE_CURVATURE_WAVES`
  instead of `is_resolved`, each frequency checked by `resolved_shift_count` (NaN beyond,
  `MtfResult.notes`; g legend "(stops short)", `curve_name`; for every other design see `c.shifted_pupil`). The
  resampled grid is made finer along a narrow pupil (`ResampledPupil.finer`,
  `FEWEST_SAMPLES_ACROSS`, cylinders only).
  `PupilWave.has_cylinder` picks these rules; `laid_on_sphere` only when the sphere is usable
  (`meets_sphere`: finite, nonzero, every ray meets it), else the rays' own directions (an
  exit pupil at infinity). `PupilWave.fresnel_number` (`fresnel_number`, the smaller section's
  a theta / lambda): below `MIN_FRESNEL_NUMBER` (10) the Debye sum is wrong ->
  `NOT_FOCUSED_REASON` for PSF (`wavefront.psf_unavailable_reason`), MTF, colour MTF, NaN Strehl
  in the sweep with a note, EE geometric only (`limit` empty). PSF and Strehl still need
  `is_resolved`; EE's limit is the unaberrated pupil (an ellipse). A line focus's own profile
  (light sheet) is #439. Image simulation stays refused (one radius, rotated). Checks: RMS =
  Zemax's to 2e-5 (cylinder_pcx, crossed_pair), tangential MTF at a line focus = an
  independent Snell trace to 0.003 and Zemax's to 0.01, a stretched Airy pattern, refused
  within 0.5 mm of the telecentric lens place (z = 50); just outside it the tangential MTF
  equals z = 20's to 0.005, Strehl an independent trace's to 5%, EE limit a stretched Airy's.
- `c.mtf`: `compute_mtf(state, field_index)` -> `MtfResult` (#174): RaCr's own wavefronts
  (`trace_wavefronts`), the autocorrelation of the pupil on direction cosines (`resampled_pupil`: a
  `PupilSurface`, the interpolation, on its even `PupilGrid`, filled a triangle at a time, `_by_triangles`;
  `_transfer`; `mtf_of_waves` shares them with `c.polychromatic`): the wavelets' from the reference
  sphere, as the PSF's (`PupilWave.mtf_cosines` = `psf_cosines`, #558: h / R, R the exit pupil to the IP, or
  the sphere `c.summed_sphere.summed_radius_mm` picks), with the phases on that sphere (`summed_phase_mm`);
  the pupil's amplitude is `PupilWave.cosine_amplitude` (energy conserving, #236;
  (J N)^-1/2 of the same cosines, #580, so on the sphere the MTF is the PSF's transform); `limit_tangential` /
  `limit_sagittal` are the same pupil with no phase. `trace_mtf_waves` (also `c.polychromatic`,
  #480): `MTF_PUPIL_SAMPLES` (129) across, traced again finer where an obstruction leaves the
  light under `FEWEST_SAMPLES_ACROSS_LIGHT` (40) samples wide (`light_width_samples`: 2 area /
  perimeter, a ring's R - r; wide vanes count too; at most `MOST_MTF_PUPIL_SAMPLES` 385, 0.4 s a
  wavelength); then `with_pupil_edge`: a pupil with no ray stopped (`rays_stopped` False) gets
  `PupilWave.edge`, `EDGE_RAYS_PER_SAMPLE` x samples rays traced at radius 1 (`trace_pupil_points`
  with the wave's chief), added to `resampled_pupil`'s interpolation (`_edge_samples`: amplitude
  scaled as the nearest grid ray's). Without, the pupil stopped at the grid's outer rays: a strip
  lost round the rim, its width set by where the circle fell among them, so the MTF went up and
  down with the grid (annulus eps 0.66: 0.0056 off at 129, 0.0076 at 167, 0.0027 at 191; perfect
  lens 0.0028 at 129, now 0.0010 at any grid). A pupil a rim cuts (`rays_stopped`, #579) gets its
  edge from `c.wavefront.trace_rim_edges`: the lattice edge `with_edge_rays` finds (`_lattice_edge`,
  shared with `_add_rim`), with no `is_smooth_between_rays` test (a perfect wavefront fails it), found
  with the obstructions seen through (`obstructions_recorded`) and `edge_locator(check_unlit=True)`:
  a side whose unlit end is only covered by an obstruction gets no ray (an SCT's secondary shadow,
  ~200 of ~1100 sides, is weighed into the cells, #395). ~880 rays in ~8 traces, 0.015 to 0.05 s a field and
  wavelength (0.4 s on a 10x objective of many surfaces). cut_cone_object_point: 129 vs 257 across 0.0041 -> 0.0002.
  Zemax's FFT MTF (S_256x256) loses such a strip too: 0.0029 off the exact curve of a perfect
  lens, its cutoff 0.7 % short, so ours is ~0.001 further from it than before #480. Empty with an `unavailable_reason` (no light,
  collimated output, no image, too little light). Too steep for the diffraction MTF (`_is_sampled`): the geometric MTF in its
  place (`MtfResult.geometric`, `instead_of_diffraction`, a note), times the same pupil's limit; `compute_mtf(geometric=True)`
  (and `compute_polychromatic_mtf`, `Bench.mtf`, `get_mtf`) asks for it anywhere (#551).
  A cell of the resampled grid that the outline of the rays cuts (#312 of evaluation) keeps the whole
  amplitude and has the share of it inside (`PupilSamples.share`, `_share_inside`: the convex hull,
  exact along m, `SHARE_COLUMNS` places across); where its centre is outside, its values are continued
  in a straight line from inside (`_continue_outward`). `_transfer` counts each product by the smaller
  of the two cells' shares or, where the edge cuts both, by the part of the cell inside both the outline
  and the outline shifted (`ResampledPupil.sides`, `_outline_sides`; never in the amplitude: a side along the shift would count share^2), so zero
  shift is `power`, sum of share x |amplitude|^2 (with vanes, their light). A shift of the outline's
  width or more gives 0 (`ResampledPupil.width`). Holes and vanes as before.
  Counted whole by their centres, a straight side moved up to half a cell: rectangles 0.0045 off their
  triangle at 129 rays, now under 0.0005. The smaller share alone was 0.0023 off next to the cutoff, and
  0.013 for a narrow pupil turned to the shift, where opposite sides cut both cells.
  `compute_mtf(frequencies=)` / `mtf_of_waves(frequencies=)` (#578; `Bench.mtf`, `get_mtf`; not the colour MTF): the curves at the
  caller's frequencies (`checked_frequencies`: increasing, >= 0, else ValueError), each worked out there (`_at_frequencies`):
  the pupil resampled on a grid whose step makes it a whole number of steps (`_frequency_grids`: the default grid for a default
  frequency, so these give the default curves bit for bit; else step f / ceil(f / default step), no coarser). f below the
  default step makes (default step / f)^2 x 40 000 samples: summed in strips of rows (`_grid_transfers`, `STRIP_SAMPLES`), never
  the grid in one piece (#440: that took some 430 bytes a sample, 26 GB for one array on a slow lens; now < 200 MB; alike to 1e-13).
  Most cells are whole in both pupils: `strip_products` sums all as whole, then corrects those the outline cuts. A geometric MTF
  asks for the limit alone (`limit_only`: no phase). Below 1 / `FINEST_GRID` (50) of the step, where one f is 10^8 samples or more:
  a shift by part of a step on a grid `PART_STEP_GRID` (10) x finer than the default (within 5e-6 of the
  strips; on the default grid itself 2e-4 off, so not for higher f). The diffraction
  limit likewise (also under a geometric MTF, `_geometric_at`, where the default reads it off its own grid: 0.0003 apart);
  0 beyond the cutoff; on the sphere NaN from the first unresolved one (`_diffraction_at`).
- `c.mtf_pupil`: the pupil between the rays (`PupilSurface`), its cells (`PupilGrid`, `PupilSamples`, `resampled_pupil`, `smooth_pupil`) and the sums of two of them (`strip_products`);
  `c.mtf` has the tracing, the frequencies and the curves. Patch `FEWEST_SAMPLES_ACROSS`, `PUPIL_OVERSAMPLING` and `SHARE_COLUMNS` there.
- `c.mtf_points` (#440): where the default diffraction curves get points between the 101 even ones, which stay with their values. So default
  frequencies are uneven out of focus: read a result by `np.interp`, never by index. `is_well_drawn` (lines within `WELL_DRAWN` 0.004 of the
  curve, else `c.mtf._add_points`; a curve that passes is the same to the last bit). The curve between: `curve_between`, a degree 7 spline through
  complex OTF / limit, even about 0. How closely the OTF must be known: `parts_of_a_step`, from the farthest ray's landing place (`geometric_mtf.farthest_ray_mm`)
  x the step, at most 1/3 cycle; parts of a step are summed on the default grid, or it and the same moved by part of a cell (`_between_steps`).
  Where that needs parts, the usual points cannot judge the curve (two colours a turn apart per step: 1 at each, 0 between), so `_add_points` works
  them out first and then judges. More than 8 parts (across a line focus; colours mm apart): `_until_faded`, `c.shifted_pupil`'s sums at
  `swinging_frequencies` from 0 until the curve has faded, lines to the usual points after; a note if it has not after 90. A narrow pupil's
  curve has a corner where its light ends (`_corners`): a point there if the lines miss it. `points_to_draw` adds the fewest that bring the
  lines within 0.001, for both curves and limits together. `points_to_send`: the few points `get_mtf` (25) and `get_polychromatic_mtf` (11) give.
- `c.shifted_pupil` (#440): the diffraction MTF far from focus, frequency by frequency, for a wave that fails `is_resolved` but whose
  phase less its quadratic bends <= `LARGEST_PHASE_CURVATURE_WAVES` (no cylinder). `c.mtf._by_frequency` decides: None, so the
  geometric MTF, if a curve would stop before the geometric one does. Phase in three parts: `QuadraticPart` and `SmoothPart`
  (Legendre, degree 8) shifted exactly, the rest looked up between the samples of the default grid (`_ShiftedPupil`), or of one 2 x finer where
  that does not resolve the product (`GRIDS`; evaluation's ideal_lens_behind_aberrated_singlet). OTF at 51 frequencies up to where the
  geometric MTF has faded, closer near 0; a spline through the complex values draws 801 points (sharp nulls: a line between
  sparse points cuts them off). `frequencies=`: each worked out and checked itself (`check_every` 1: every fifth, as for the default
  ones, let unresolved ones through before one past the cutoff); past the cutoff 0. `geometric` False, no note unless a curve stops.
  How far it must go (`resolves_up_to`, 4 steps) is `geometric_mtf.sampled_frequency`: the same half wave per step, so it does (1.05 to 20 x).
- `c.geometric_mtf` (#551): the geometric MTF, |sum of ray_light exp(-2 pi i f y)| over the rays of `trace_mtf_waves`
  (no histogram of the LSF; wavelengths equal power, each ray where it lands). `c.mtf._geometric_result` multiplies it by
  the diffraction limit (Zemax's "Multiply by diffraction limit"; its manual: "should always be used"),
  read off the limit's own frequencies. `sampled_frequency`: f x step between grid neighbours <= 0.5 cycle for all but 1 %
  of the light, NaN beyond (a note and "(stops short)" in the legend; `frequencies` goes x1.2 past it). `frequencies`: to where both curves stay under `FADED` (searched to 8 / RMS radius), x1.2.
  Checks (`test_geometric_mtf`): uniform disc = |2 J1(x)/x| to 0.002, truncated Gaussian to 0.001, = diffraction MTF to
  0.014 (12 waves defocus at f/2.5) and 0.012/0.021 (MPD129-G01 at 0.25 deg, 4.1 waves of coma). ~0.1 s (MPD129 1 deg),
  slow path only (MTF tab in front).
- `c.height_colours` (#360): "Colour by height", a view of one fld: `HEIGHT_RAY_COUNT` (7) drawn rays
  (`trace_fast(ray_count=)`, OS's `rays_per_field` untouched), class = |height| step (`fan_ray_classes`); spot
  rings by `SpotResult.drawn_pupil_radius` (`spot_ray_classes`; kept through `refit_sparse_spots` as the
  pattern's radius); `fan_points_by_class` reads the fan's lines at those heights; `colour_by_height_reason`.
- `c.pupil_density` (#236): `cosine_jacobian` J = |d(l, m) / d(px, py)| of a wave's rays by
  finite differences on their grid (holes allowed); `psf_weight_factor` sqrt(J / N^e) (the factor on
  each ray in `PupilWave.intensity`, via `PupilWave.psf_ray_weights`: J of `psf_cosines`),
  `cosine_amplitude_factor` (J N^e)^-1/2 (the MTF's pupil, `PupilWave.cosine_amplitude`: J of
  `mtf_cosines`); on the reference sphere both are the sphere's own J (#580); `OBLIQUITY_EXPONENT` is e (0).
  `side_shares` (#591): a cut field's grid lies on the light's edge (`light_box`), so a ray of an outer line
  counts half a cell on a straight side, a whole one on a round rim, in between by the widths of the outer two
  lines, plus the strip between the box and the light's edge (`LightBox.left_outside`). `PupilWave.side_share`, in `ray_light`, `psf_ray_weights`, the Parseval total and `fraction_through` (so PSF,
  Strehl, EE, geometric MTF, star test, tolerancing); NOT in `cosine_amplitude` (the diffraction MTF gives its edge
  cells their share itself, `mtf_pupil._share_inside`) nor in `nodes` (RMS). 8 x 4 mm, 33 rays: Strehl 0.272 -> 0.312 (0.311).
  `PupilWave.psf_total_over_peak_mm2` is the Parseval integral `c.encircled_energy` divides by.
  `grid_holes` (#374): grid nodes with no light but light on both sides in their row or column (an
  obstruction's shadow); `c.mtf_pupil.resampled_pupil` masks them (else the interpolation fills the
  hole), and `c.encircled_energy` then takes its limit numerically from the same pupil, unaberrated
  (also for vanes weighed in, `open_share`). `grid_derivative`: finite differences over a grid with holes.
  `c.encircled_energy` radii: `RADII` out to the reach plus `NEAR_RADII` within 10 Airy radii, and the
  PSF curves from a second square that close in (#472), so a spot many Airy radii wide keeps the
  perfect lens's and a sharp core's radii right.
- `c.vane_shares` (#413, #395): spider vanes narrower than a grid cell, and the cells a body's
  edge cuts. `trace_wavefronts(vane_shares=True)` (`compute_psf`, `compute_mtf`, `c.polychromatic`
  MTF, `c.encircled_energy`; not the sweep, map, tolerancing, star test, fans, rim or quadrature
  rays) traces the grid within `obstructions_recorded` (each `ObstructionAperture.clip` swapped:
  nothing stops, crossings kept, none for one seen through); `open_shares` maps each ray's cell onto the obstruction's plane by
  `grid_derivative` of the crossings over rows and columns and counts `SUBSAMPLES`^2 points over
  cells within reach of a vane or the body's edge (twice that for an ellipse; deeper inside: 0) -> `PupilWave.open_share` (empty
  without an obstruction: byte-identical); a slope missing at the pupil's rim (no neighbour) is
  its neighbours' mean (`_filled_from_neighbours`, #424). `fraction_through` of the whole pupil's
  grid is `lit_share` (#424): each cell's part inside the unit disc, the empty cells reaching into
  it taken by a neighbour (`_rim_cells`), counted per point (overlaps once) on a Fibonacci lattice
  (`LIT_SHARE_POINTS`); kept over the fitted grid's staircase when only obstructions cut it
  (`PupilWave.rays_stopped` False). Within 5e-5 of the exact lit area at 65 rays (was 0.4 % off).
  Only with `trace_wavefronts(exact_light=True)` (`compute_psf`, which shows it); the MTF and EE skip it. It multiplies the field weights (`psf_ray_weights`,
  `cosine_amplitude`, `nodes`), the light (`ray_light`: `fraction_through`, geometric EE) and the
  Parseval total once; the MTF's zero-shift term is the light, not |phasor|^2
  (`ResampledPupil.power`). A cell covered whole is dropped (a hole) but kept as
  `PupilWave.shaded` (only those next to a lit ray), which `c.mtf_pupil.resampled_pupil` adds with no light, so the pupil falls to 0
  across a cell at the body's edge, not at a step. Accuracy on 200 mm f/5, 4 x 1 mm vanes: vanes'
  effect on MTF within 0.002 of an exact mask (0.0003 beyond the first steps), EE within 0.001; a
  spike blurred by the cell's sinc far out (0.7 of its intensity at 50 um on the 65 grid). Annulus
  MTF at 129 rays (`test_obstruction_analyses`): 0.0042 off at eps 0.5, 0.0031 at 0.3 (0.0070 and
  0.0046 as a staircase), against 0.0028 unobstructed: those were before #480, most of it the
  outer rim's lost strip. With the pupil's edge traced: 0.0010 unobstructed, at 129 rays 0.0020 at
  eps 0.5, 0.0034 at 0.66; the rest is the shadow's edge rounded over a cell, hence the finer grid
  for a thin ring (0.0019 to 0.0022 for eps 0.5 to 0.75). EE is ~0.005 off at any grid, obstructed or not.
- `c.ray_fan_vanes` (#394): a ray fan along a spider vane (within `ANGLE_TOLERANCE_DEG`, inside its
  width, found by tracing the fans within `obstructions_recorded`) is moved across the pupil just
  past the vane's edge (`fan_offsets`), along the pupil's chord there (`FanOffsets.pupil_points`); `RayFanResult.note` says so (GUI panel, report figure). No
  trace without vanes.
- `c.focus_curves`: `compute_through_focus` -> `ThroughFocusResult` (window spans the IP and
  the focus), `compute_field_curvature` -> `FieldCurvatureResult` (Zemax's definition, #215: the
  focus of four rays 0.001 of the beam radius beside each swung chief ray, Coddington, not a
  fan's best focus; see the log; 11 angles from 0 to `fields.largest_field_angle_deg`, the design's most oblique
  field, as Zemax and the distortion curve, no longer a fixed 10 deg). Empty, with `unavailable_reason`, where there is
  no focus. Rays parallel to rounding (`PARALLEL_SLOPE_DIFFERENCE`) never cross: a cylinder's
  section with no power has a NaN curve and `note` "No sagittal focus" (#401).
- `c.light_guide_image` (#330): the spot diagram of a light guide, the image of its whole core:
  `compute_core_image` (`OM.compute_core_image`, at the EP; 19 points evenly by area, a
  sunflower, `core_sample_points` via `collection.disc_points`, x every wavelength; slow path,
  ~0.15 s) and `core_image_from_spots` (the fast path's, from the guide's own 3 points, weighed by
  `guide_point_shares`: centre 1/2, each rim 1/4; also `core_light_by_wavelength`). `CoreImage`: drawn rays about the centroid, RMS
  radius. `g.analysis_panels.SpotPanel.show_core_image` draws it (no Airy disk).
  `compute_core_on_detector` (`OM.compute_core_on_detector`): the same points' light at the
  detector, per wavelength (`core_light_by_wavelength`, also the fast path's of the guide's own
  points); the Detector tab then names wavelengths, not flds (`DetectorPanel.show_result(names=)`).
- `c.design_summary` (#520): `compute_design_summary` and `DesignSummary`: the first-order values, spot sizes and a light guide's core image, the one source of `Bench.summary` and the MCP `get_summary` (scripting.md).
- `c.availability`: the rules for when an analysis means nothing (#114), "" or a one-line
  reason: `focus_reason` (`focusing.real_focus_z`), `through_focus_reason`,
  `field_curvature_reason` (also needs a fld off axis), `psf_reason` (never for being collimated, #596: the star test has `wavefront.no_image_reason`), `mtf_reason` (collimated output only);
  `unavailable_reasons` greys out MW's tabs (one wavefront of the selected fld for PSF and MTF,
  `wavefront.selected_wave`; its spot passed in by MW from its last exact redraw); with a light guide, every analysis of one fld
  (`c.light_guide.NOT_FOR_LIGHT_GUIDE`, #330). The rule is in the compute functions (#331):
  each of those analyses asks `light_guide.light_guide_reason` first and returns an empty result
  with `unavailable_reason` (`RayFanResult` and `overlays.Annotations` have one for it;
  `compute_back_aperture` keeps the flds' footprints, only the scan goes, so pupil walk and
  power). The report, tools, `Bench` and plots by name only pass the reason on. An afocal design
  imaging a tissue phantom (`is_afocal_phantom`: a phantom whose light can be followed, collimated output, detector) has no image:
  `NOT_FOR_AFOCAL_PHANTOM` get `AFOCAL_PHANTOM_REASON` (`afocal_phantom_reason`); with a cylindrical
  lens `c.cylinders.NOT_FOR_CYLINDERS` get `CYLINDER_REASON` (#365, #401); the report's
  left-out cards and the window's greyed tabs alike (#335, #348). `first_order`: focal lengths and f-number worth
  quoting (none if `is_nearly_afocal`), for the summary and the reports (#130). `is_nearly_afocal`
  judges a beam at an angle by the same beam on the axis (#459: an eyepiece's edge beam leaves a
  little out of collimation); `design_is_nearly_afocal` for the window's status bar.
  `has_afocal_output`: beams by `is_nearly_afocal`, object points by `images_at_infinity`
  (collimated, or collimated on the axis as for beams, #464: coma of a collimating OAP; image >
  10x the longest lens f from the last lens, #166); EFL still quoted.
- `c.distortion`: `compute_distortion` -> `DistortionResult`: grid distortion, and the curve
  against object height (finite object) or field angle (beams, against f-tan and f-theta, #48);
  traced by RaCr. With an afocal output (`c.availability.has_afocal_output`) the "image" is
  the slopes (or angles) of the leaving rays and the scale the angular magnification (#124);
  for a finite object imaged at infinity, slope against object height, scale 1/f (#166).
  Afocal f-theta is Zemax's tan(leaving angle) / (m * field angle) - 1, not the angle's (#211).
  With a cylinder (#401): `magnification_x` (a near-axis beam or point in x) scales the ideal
  grid along x, and `grid_distortion_percent` is Zemax's distance moved / ideal radius (signed
  by the radial change); otherwise radial (equal in a design of revolution; scan grids need it).

- `c.field_sweep`: `compute_footprint` -> `FootprintResult` (every fld's true spot on the IP;
  the selected fld scanned over +/- angle, and its chief ray over a grid of x and y angles (2D
  field of view, #108): field of view = chief ray's extent, #45 #78);
  `compute_rms_vs_field` -> `RmsVsFieldResult` (angle 0 to max, each wavelength of the flds,
  Airy radius, #46; unavailable where every wavelength leaves parallel, as `wavefront.leaves_parallel` has it); `compute_back_aperture` -> `BackApertureResult` (`PlaneFootprint` of every
  fld and of a scan on the marked element; `walk_mm`, #44; on SMOD4.5 matches Zemax's footprint
  extents to 4 decimals); `default_max_angle_deg`. GUI: `g.sweep_panels`.
- `c.footprint_diagram` (#238, Zemax's Footprint Diagram): `compute_footprint_diagram(state,
  element, surface, fields, wavelengths_nm)` -> `FootprintDiagramResult`: every field's rays
  (`FieldFootprint`: area rays then the rim ring, `inside` the clear aperture, `on_rim`) on any surface;
  plots draw the rim ring only, as Zemax (`rays_drawn(fp, fill_beams)`; GUI "Fill beams" box,
  `Bench.plot(..., fill_beams=True)`), the numbers use every ray,
  with Zemax's numbers (`ray_x_range_mm` `ray_y_range_mm` `max_radius_mm`
  `aperture_diameter_mm`, `fraction_inside`). `footprint_surfaces` lists the choices (each element,
  each surface of a lens, the image plane; no fold mirror), `resolve_surface` takes an index, id,
  name or `IMAGE_PLANE`, `default_surface` is the back aperture, else the stop, else the first
  lens, else the image. The trace is `c.field_sweep.trace_to_surface` (shared with the back
  aperture); texts and view size for window and report: `summary_lines`,
  `headline_text`, `legend_label`, `view_half_width_mm`. On SMOD4.5 the back aperture's ray Y
  min -11.5586 and the image's max radius 0.4736 are Zemax's. GUI `g.footprint_diagram_panel`;
  report `r.footprint_figures`: the summary is fixed at the bottom right and `place_legend`
  measures the legend, trying each font size (largest first) with 1 to 4 columns and a narrower
  plot (`LEGEND_LAYOUTS`) until it clears the summary and the right edge (tested with 1-30 fields,
  one or three wavelengths). Fields are coloured by the design's rule (`c.field_colours`; default
  by wavelength, so one wavelength draws all in one colour, told apart by `FIELD_MARKERS`).
- `c.alignment_card` (#448, GUI only): `compute_alignment_card(state, plane, rays)` ->
  `AlignmentCardResult`: the light of every fld on a card at a plane (`card_planes`: IP, EP while
  separate, every `footprint_surfaces` surface; `default_card_plane` EP else IP), one irradiance
  picture per wavelength (`CardLight`, brightest pixel 1; its `share`, `polarisation.share_at`, is what
  polarisers and cubes leave: the panel dims the light by it and names it), the selected fld's D4-sigma diameters
  and centroid. The card has a fixed size (Rob 261221: `CARD_HALF_WIDTH_MM`, rings
  `RING_DIAMETERS_MM` 5 to 25 mm across); light beyond it spills off. Rays by
  `field_sweep.trace_to_surface` weighted by `beam_profile`. Each ray
  shared bilinearly between 4 pixels on a canvas wider than the card, then smoothed by 1.5 ray
  spacings round each beam only and cut to the card (`_irradiance`): binning whole rays gave a
  ~10 % moire; smoothing only the card dimmed its edge by half under a wide beam. Sparse rays
  (fewer than `RAYS_PER_SMOOTHING` under the first width, as in a strong-SA halo) are smoothed
  wider, per ray not per pixel (sharp edges stay sharp, light kept), up to `SMOOTHING_LEVELS`
  widths each twice the last, on coarser grids (`_smoothing_shares`, `_smoothed`). Ray budget shared by the flds
  (`rays_per_field`: `SETTLED_TOTAL_RAYS`, `DRAG_TOTAL_RAYS`). Pencils (`_source_maps`): one more
  trace of 5 thin beams per light from its launched chief ray (moved `NUDGE_MM`, tilted
  `NUDGE_RADIANS`; fill-stop off, no guide) give `SourceMap` A (shift) and B (tilt) on the plane.
  `card_spread` -> `CardSpread`: a light guide's core is its centre traced once, convolved with
  the core's disc carried by A (`_core_kernel`, FFT); diffraction as an ideal Gaussian beam's,
  a blur in quadrature with the smoothing: a beam (`BeamField`) B * lambda/(4 pi sigma_x) from its
  launched width, a point A * lambda/(4 pi sigma_theta) from its launched cone
  (`PlaneFootprint.source_spread`, `source_chief`), lambda / n of the source medium. Covariance terms between x and y dropped. D4
  in quadrature (`d4_sigma_mm(light, spread)`). Checks: a 2x relay's 12 mm disc, a Gaussian's
  D4-sigma = its 1/e^2 diameter, the picture within 2 % of the true Gaussian, sqrt(b^2 + (4r)^2)
  behind a collimating lens, a focus 4 f lambda / (pi D), w(z) at 1 and 3 zR, a bare fibre (0.2
  mm, NA 0.22, 22 mm) round and within 2 % of its true profile.
- `c.collimation`: `compute_collimation` -> `CollimationResult` for the selected fld: RMS
  divergence after the last lens (as `c.gap_optimisation`'s merit), diffraction angle (from the width
  of all the light), output and input diameter across the beam, angular magnification;
  `is_collimated` below 1 mrad (#39). Slow path only (the window calls it once changes settle).
  **A beam's width, everywhere it is shown**: of the light that gets through, in front as behind (the
  same rays, as launched and at the last lens), so the ratio is the lenses' own however the beam is
  cut. Gaussian: the 1/e^2 diameter, not the edge of the drawn rays (1.5 x that when scanned),
  or to the hard edge where it is cut closer in; `width_is` says which (`EDGE`,
  `GAUSSIAN_WIDTH`, `PARTLY_CUT`, `CUT_EDGE`). Shown by a ring of unweighted rays at the 1/e^2 radius in the
  one trace. Rays only: not a waist's width near a focus. `BeamWidening`: the same ratio for rays that
  `c.gap_trials` traces; both take `design_check.field_nearest_axis` (scanned: the beam turned least). `BeamCrossingResult.beam_diameter_mm` keeps the
  same rule by `light_fill_factor`. Not beam widths, so rays' edges: footprint ranges (as Zemax),
  the f-number's "beam clipped to".
  With a cylinder (#365): `x_section`, `y_section` (`SectionBeam`: output/input width along x or y,
  `width_ratio`, angular magnification of a tilt in that section) in place of the diameter and
  magnification (NaN); the diffraction angle is of the narrower width.
  `plot_geometry.collimation_text`/`collimation_status_texts` show the sections.
- `c.focal_rays`: `compute_focal_rays` -> `FocalRaysResult`: one fld's meridional fan at every
  wavelength of the design near the IP, as straight lines, with each best focus (`real_focus_mm`
  = `focusing.real_focus_z`, so it agrees with autofocus, #167); `focus_groups` = flds alike but
  for wavelength and colour (#82). `fan_rays` (15; 7 for "Colour by height") and each ray's
  `WavelengthRays.pupil_y` (#360). `FocalRaysResult.colours`: the fld's colour
  (`field_colours`) with one wavelength, else by wavelength; window and report use it.
- `c.best_focus`: where straight rays have their smallest RMS, from positions and slopes:
  `best_focus_offset` (flat), `best_offset_on_image` (curved IP). Used by `c.focusing`,
  `c.focal_rays`, `c.focus_curves`, `c.key_planes`; its own module so they import no cycle.
- `c.overlays`: `exit_pupil_distance_mm` (the exit pupil from where a near-axis chief ray and the
  axis ray cross, by their slopes, so a misaligned build (#252) and a tilted plate (#542) keep it; for `c.wavefront`); `compute_annotations` -> `Annotations` (teaching overlays, #85): real chief and
  marginal rays (aimed through the stop), stop and paraxial pupils (near-axis rays' axis
  crossings; left out, with a note, where the light cannot be aimed through the stop, #532; a scanned beam with no stop chosen: the fast scanner stands in, marginal rays = the beam's edges, #502), cardinal points (OL paraxial of the lenses alone) and lengths; groups `RAYS`
  `PUPILS` `CARDINAL` `LENGTHS`. Wording in `r.explanations.TEACHING_EXPLANATIONS`.

- `c.glass_path`: `central_ray_path` -> `CentralRayPath`: the surfaces one fld's chief ray
  crosses and its path in each glass (one trace); glass data questions (`refractive_index`,
  `absorption_range_nm`, `dispersion_range_nm`, `has_dispersion_formula`,
  `formula_range_notes`; `extrapolated_index_warnings`: the same at the design's own wavelengths, among the
  bench's warnings: status line, `DesignSummary`, report). Absorption data are used only near their
  range (`transmission.ABSORPTION_MARGIN`); a material with no formula gives no GDD.
  `CentralRayPath.media`: the path in each filled gap (#188), SP gap from the SP crossing;
  `absorption_data` (water's k from Hale, `c.materials.absorption_source`). `CentralRayPath.black_boxes`
  (#289): each box as `BlackBoxCrossing` (name, `Surrogate`, the ray on its input plane, from
  `BlackBoxInteraction.input_rays`); a box has no glass, so no pieces or surfaces.
- `c.transmission`: `compute_transmission` -> `TransmissionResult` (per surface, per glass, per
  lens, `notes`), `compute_transmission_spectrum` (#88). Coating reflectance:
  `l.catalog.CatalogEntry.coating_reflectance`, looked up by vendor and part number; where the catalogue
  does not state it, the user's (`c.lens_coating.coating_source`, #316, bench.md). Plots:
  `r.glass_figures`; report cards: `r.glass_report`; window: `g.glass_readout`, `g.glass_dialog`.
  Filled gaps: `TransmissionResult.media` (total includes them); `DispersionResult.media` likewise.
  A black box passes its measured whole-box value (`l.whitebox.BOX_TRANSMISSION`, `BoxTransmission`:
  table + source; only the Cousa, 0.86, #289), as `TransmissionResult.black_boxes` (`BlackBoxLoss`,
  in the total) and `TransmissionSpectrum.black_box` (cut to its range, NaN outside it for given
  wavelengths, like the GDD); the source is in `notes`. Any box without one -> NaN and
  `black_box_reason` (the whole design: a total without the box would mislead). `leave_out=`: elements
  neither counted nor listed (`c.collection`: up to the objective; the report, the comparison and the footer: `objective_elements`, the objective as
  far as it can be told; with light sent back, from the back aperture mark to the return mirror on both passes), so a box among them need not have one (#429). All of it is the central ray, every
  face head-on; `TransmissionResult.absorption` = glass and media only, `boxes_and_polarisation` = the part `c.ray_losses` leaves
  to the central ray. A glass whose table is k = 0 throughout (B270) has no data (`glass_path.absorption_range_nm` None).
- `c.face_reflection` (#540; numpy only): what a face reflects at an angle, unpolarised (mean of s and p at that face).
  `Face` (indices, `normal_reflectance` as `c.transmission` has it, `model`): `FRESNEL` (bare, cemented, in a medium;
  exact), `FILM` (one layer, `stack_reflectance_at` = characteristic matrices, exact for the layer; a maker's "MgF2" =
  its limit + the layer's rise), `HELD` (user's fixed value, a dichroic's coating: same at every angle), `BROADBAND` (a
  maker's coating, known only head-on: `face_reflectance` -> `ASSUMED`, `LEAST`, `MOST` = head-on + 1, 0.5, 2 x the rise; `reference_rise` = a quarter-half-quarter
  design's band-averaged rise x `RISE_SCALE`, never below 0). `incidence_cosines`: the angle from the ray's directions before and
  after the face (Snell in vectors), no surface needed. Every model = `normal_reflectance` head-on.
- `c.ray_losses` (#540): `design_losses(state, wavelength_nm, catalog, leave_out)` -> `DesignLosses`: the `Face`s (`design_faces`, from
  `glass_path.surface_crossings` and `transmission.normal_reflection`) and the `GlassRun`s (`glass_runs`: absorption per mm up to
  a surface). `RayLosses(losses, rays).trace_in_turn(surfaces, rays, first)`, a surface at a step, keeps `passed`
  (3 x rays), `faces_passed` and `by_element`. Black boxes and polarisation stay the central ray's (counted once). Used by `c.collection` and `c.scattered_collection` (collection.md), never on the fast path.
- `c.polarisation` (#592): the light's Jones vector behind each wave plate, polariser, cube and mirror, per wavelength:
  `compute_polarisation` -> `PolarisationResult` (`steps`, `share`, `warnings`, `notes`), `compute_all_wavelengths`, `share_spectrum`. No ray is traced.
  **Frame rule** (derived in its docstring): the vector is in the unfolded path's x, y, so a mirror leaves it as it is, a plate's axis is the same number
  on both passes, and only the hand of circular light needs the number of folds. Unpolarised light = two columns that do not interfere.
  `transmission.total` is multiplied by the share (after the losses of `leave_out`), so light delivered has it too. `is_followed` is False for unpolarised
  light with none of these parts: nothing is calculated and every number is what it was. Never let it touch a ray.
  Catalogue parts (`c.polarisation_parts`, bench.md): `retardance_waves` follows the crystal's dispersion and the whole number of waves of a maker's plate, and is constant for an achromatic one (warned about outside its wavelengths);
  `straight_shares` and `turned_shares` of a maker's cube need not add up to 1, what is missing is the step's `absorbed`.
  **Unknown phases** (a coating's, s against p): a mirror met at an angle (`_delays_s`; head-on there is no s and p, on a curved one either) and a split add none, with a warning where s and p are in step (`_s_p_coherence`, > 0.05) and a share further on depends on it (`_matters_behind`; else a note); what a polariser or polarising
  cube leaks is out of step with the rest (`_out_of_step`), the middle of what is possible. `share_range`, `leaves_range` (steps, result): least and most over 4096 random sets of phases,
  one per coating or polariser from the first that matters on (`_coatings_from_first_of`, `_possible_shares`; same way through a cube twice = same phase); shown beside the share if > 0.5 points apart (`share_words`), warned about at the end of the design if > 2.
  Not modelled: rays at an angle to a plate or cube, tilted plates' s and p losses, cage cubes' dichroics.
  A polarising cube set to turn, reached by light that is under `S_SHARE_MIN` s (not by the share turned: the typical Tp leaks 5 %), adds a note of the angle it turns and the one it lets through.
  Shares shown as percentages go through `percent_of`, so one share rounds the same everywhere; `plot_geometry.field_of_view_sizes_mm` likewise shows a size that is rounding as 0.
  Tests: unit `test_polarisation` (formulas, files, tools), `test_polarisation_in_space` (ranges too; random folded benches against 3 x 3 matrices in space, `tests/polarisation_in_space.py`).
  `compute_polarisation` keeps its last results by `what_polarisation_needs` (all but z and wavelength): the window asks for one several times at each step. `SHARE_NAME` ("Left by polarisation") is the share's only name in windows and reports.
- `c.light_on_target` (#592): of a beam's light, what lands on the detector (else the IP): `compute_light_on_target` -> `LightOnTarget`: `share` =
  `arrives` (`detector.pupil_points` rays weighed by `ray_weights`; rims, apertures, housing, active area, acceptance; `lost` by place) x `glass`
  (`c.ray_losses` over the rays that land x black boxes; without the objective's, `objective_to_leave_out`; NaN = unknown, left out with a note) x
  `polarisation`. Each loss in one of them only. The first two (`Landing`) are kept by `all_but_polarisation(state)`; `follow_polarisation` gives the number
  after a turn of a plate with no trace (None if anything else changed); `collection.with_polarisation` does it for light delivered. Of a Gaussian beam: the light within its
  width; of a scanned one all of it, `scanners.launched_power_share` being what falls on the first scan mirror (the rays start on it), the rest in `lost`. `OS.source_power_mw` (`c.source_power`, optional, moves nothing) adds `power_mw`. Not for object points (`unavailable_reason`): `c.collection`.
  Where the rays miss (a tilted return mirror) it is 0, while the polarisation share, of the light along the path, is not.
  Tests: unit `test_light_on_target` (Malus, Fresnel, areas, Gaussian by hand).
- `c.dispersion`: `compute_dispersion` -> `DispersionResult` (`pulse_duration_fs`),
  `compute_dispersion_spectrum`, `group_velocity_dispersion`, `broadened_pulse_fs` (#87). A black
  box adds `Surrogate.group_delay_dispersion_fs2` (`c.black_box`; `DispersionResult.black_boxes`,
  also among `lenses`): lambda^3/(2 pi c^2) d2P/dlambda^2 of the surrogate's path `E` of the central
  ray, exact second derivative of the interpolating sum of powers; only inside the file's
  wavelengths, so the default spectrum is cut to them (`DispersionSpectrum.notes` says the range).
  Each of the two refuses on its own reason (window: `g.glass_readout`, `g.glass_dialog`; report:
  `r.glass_report`; `get_dispersion["black_boxes"]`). A datasheet objective's own GDD is not
  known, nor its losses: `transmission.objectives_not_known` names it for both, their
  `objectives_not_counted` (results and spectra) carry the names and every place that shows either
  number says so; an ideal lens has only its note. `objective_to_leave_out` is the other thing: a
  choice for the transmission alone (Cousa, black boxes, up to the back aperture).

- `c.vignetting`: `compute_vignetting` -> `VignettingResult` (#50): the selected fld swept from 0;
  share transmitted (also cut by the image surface's clear opening, `image_surface.
  inside_image_aperture`, named "the image surface's aperture"; #225) and `Blocker`s (the element
  that stops each lost ray), and relative
  illumination with the aperture filled (`stop.with_stop_filled`; for a scanned beam not filling a stop, the beam as
  set: power through x `scanners.launched_power_share` per area scanned, `of_scanned_beam`, #502): light through per patch of
  scene over the image area the chief ray maps it to (`covered_area`: polynomial fit over the
  pupil). NaN for a collimated output with no image (`wavefront.output_is_collimated`) and diverging
  beams. With the EP in front of the stop the stop is in `stop.stop_holder(state)` (the whole
  design), not in the cut-off one: `stop_name`, `stop_chosen` read it there (#263). Plot data: `plot_geometry`
  (`vignetting_curves`, `vignetting_text`, `vignetting_notes`); GUI `g.sweep_panels`.
  `outside_clear`: light not lost but outside a stated clear aperture, per angle (next entry).
- `c.clear_aperture` (#145): light that passes a lens outside the clear aperture its vendor states (Thorlabs; `stated_clear_mm` looks
  it up in the catalogue at each use), which RaCr traces and warns about. `lenses_lit_outside` in `trace_fast`
  (`FastTrace.lit_outside_clear`; about 0.1 ms): does any ray already traced, blocked or not, land there? Only then
  `light_outside` traces 600 rays per fld and weighs them (`ray_weights`): share of the light launched that reaches the image after
  meeting any face of the lens outside the stated size (light an iris behind stops anyway is not counted), `LightOutside` per lens, from `LIGHT_SHARE_MIN` (1 %) up. Sentences:
  `LightOutside.text` (`short_text` for the status bar: share and lens only), `plot_geometry.outside_clear_warnings` (names the worst fld). `clear_diameter_in_mount(part)`: the aperture the light collection search counts on (collection.md). Shown by `g.status_readouts` (not
  weighed during a drag; a lens no longer lit there drops out), the report's ray diagram and vignetting card, `DesignSummary.warnings`.

- `c.wavefront`: `trace_wavefronts` -> `PupilWave` (the class and what is summed over its rays: `c.pupil_wave`): each ray's phase about the exit pupil's
  reference sphere centred on the chief ray's point on the IP, as Zemax's OPD (start path + OL's
  `opd` + `to_reference_sphere_mm`, whose radius is `c.overlays.exit_pupil_distance_mm` over the
  chief ray's N; infinite = plane-wave extrapolation; start and end paths times the SP and
  IP media's n, #188; `cosine_l/m` are the rays' own, optical, n' times them); wavefront error (piston and tilt
  removed by `PupilWave.without_tilt`, every ray counted by its amplitude, #244: a plane in the rays' cosines `cosine_l/m` where there is an image, in the
  normalised pupil coordinates `pupil_x/y` for a collimated output (`tilt_in_pupil`), #243 #219), PSF (Debye sum, `intensity`, over the waves `psf_cosines`: each ray's wavelet from its
  point on the reference sphere to P, `directions_from_sphere`, not the ray's own `cosine_l/m`,
  which RMS and tilt keep, #198; the MTF lays its pupil on them too, `mtf_cosines`, #558; on a curved image both are along the
  axes of the image surface's tangent plane at P, `PupilWave.tangent`, #570: see the rule), `strehl` (peak search). `compute_psf` -> `PsfResult`
  (#49), `compute_wavefront_vs_field` -> `WavefrontVsFieldResult` (#47): both and the two result classes
  (with `judge_waves` -> `WaveQuality`: traced waves to Strehl ratio, bound, RMS and notes for any list of flds, shared with the map below) live in `c.wavefront_results` (split from `c.wavefront`; it imports `wavefront`, which does not
  re-export them; `with_quadrature` is called as `wavefront.with_quadrature` so that a
  test's patch of it takes effect). Collimated output:
  `PupilWave.against_plane_wave` (`collimated` in the result; its PSF is an angle, next entry; phases on a plane across the
  chief ray, `_on_plane_across_chief_ray`, #219). Collimated is the design's, not the field's: an
  aberrated off-axis field over the divergence limit, its axial light collimated, is compared
  with the plane too (`wavefront._mark_collimated_off_axis`, `PupilWave.axis_collimated`, #406). IP far from any focus and
  not collimated (#218): the wavefront and RMS are given as Zemax's (defocus included); PSF and
  Strehl only where `is_resolved`, else `PsfResult.unavailable_reason` = `OUT_OF_FOCUS_PSF_REASON`
  (with `rms_wavefront_waves` set). Grids: `pupil_grid`,
  refined to `FINE_PUPIL_SAMPLES` where too steep, and no PSF if still too steep: then only a bound on the Strehl ratio
  (`c.strehl_bound`, `PsfResult.strehl_bound`, `WavefrontVsFieldResult.strehl_bound`; strehl 0 where <= 0.01, #551;
  not for a collimated output or an unfocused cylinder).
  Where the first grid over the whole pupil has blocked rays (`PupilWave.some_rays_cut`),
  `c.pupil_fit.find_light_box` finds the light and the same number of rays are laid over its box
  (`_box_grid`; `fraction_through` from the area they stand for). `PupilWave` also keeps each
  ray's `pupil_x/y` and `image_mm`; `trace_pupil_points` traces chosen pupil points (fans);
  `trace_wavefronts(edge_rays=True)` / `with_edge_rays` (#261): for a cut field whose wavefront is
  `is_smooth_between_rays`, rays on the edge of the light (`PupilWave.rim`, found by `c.pupil_fit.edge_locator`)
  and the triangles of the lit part (`c.rim_quadrature`) so that `PupilWave.nodes`, which `rms_waves`
  and the map's RMS and P-V integrate over, has the edge in its place; off by default, on for
  `compute_psf` and `compute_wavefront_map`; PSF and every other consumer use the grid (the MTF
  takes only the edge's places, `trace_rim_edges`, #579);
  `no_image_reason`, `widest_without_aliasing_mm`, `psf_centre_mm` are shared with
  `c.encircled_energy`. RMS of an UNCUT pupil (#271): `with_quadrature` (also `trace_wavefronts(quadrature=True)`;
  `compute_psf`, the sweep, `compute_wavefront_map` call it) traces the field again at the polar Gauss-Legendre
  points of `c.pupil_quadrature` (12 rings in r^2 x 36 spokes = 432 rays, one trace for all the sweep's fields, the
  grid's reference via `ChiefRay`) and `PupilWave.nodes` integrates over them (`quadrature`, `quadrature_share`);
  not for a cut pupil (edge rays, or `c.cut_pupil_quadrature`) or one with jumps from ray to ray (`has_no_jumps`: largest grid step over 4 RMS; 2.7 at worst on smooth wavefronts, 5 to 13 on twinkle_collection and 4f_scan_system). PSF and MTF stay on the grid; the sweep's Strehl is summed over these points where the wavefront is not too steep for them (next entry, #571). GUI `g.wavefront_panels`; report `r.wavefront_figures`.
- `c.rim_diffraction` (#581): a note, no number changed. `diffracting_rims(state, lights)` -> `DiffractingRim`s per light
  (element, name, `fresnel_number`, `cuts_light`, `share_cut`, `share_left`, `mtf_error` / `strehl_error` from
  `ERROR_BANDS`: the worst of a Fresnel sweep, repeated in part by its test; no limit under 30 zones, only what tests
  showed): each rim, aperture, mirror or obstruction edge that cuts the light, or whose shadow comes within 1 / sqrt(N)
  pupil radii of its edge, with N < `LARGEST_FRESNEL_NUMBER` (1000). N = 1 / (the shadow's shift over the pupil, in pupil
  radii, for a field tilt of one wave per pupil radius), from the chief ray and two rays near it: sum over the gaps
  from the pupil of wavelength x L / (n y1 y2), y the ray's height above the chief ray (Lagrange's invariant; 2 x 2
  matrices, the worst direction counts; the pupil is the sphere `summed_sphere` picks). Gaps the light crosses in one
  straight line are summed as one, so a pinhole in a focus does no harm; unknown (silent) in front of a lens exactly in a
  focus and beyond a black box. Shadows from `grid_trace`'s rays, a cubic along each spoke through those that met the surface.
  `rim_notes(state, lights, "mtf" | "psf" | "strehl")`: one sentence, in `MtfResult.notes`
  (`compute_mtf`, not the geometric one), `PolychromaticMtfResult.notes`, `PsfResult.notes`, `WavefrontVsFieldResult.notes`
  (a collimated output's too), so in the report, tools and the panels' tooltips; none within `without_rim_notes` (MW's live
  plots while the EP is dragged). The sweep checks its angles at the longest wavelength only (fewest zones). One trace
  of 219 rays a light, no cache: 4 ms a result on most benches (131 designs: 90 % under 10 ms), 0.1 to 0.2 s where a
  field is aimed at a stop inside a patent objective (the aiming; its MTF takes 2.6 s), on top of each settled update of
  each such plot in view. Not in: encircled energy, star test, image simulation, status bar.
- `c.own_focus` (#646): a fld point judged at its own best focus, so field curvature and tilt are no blur; one shift for x and y
  (astigmatism counts) and for wavelengths used together. `at_own_focus(waves)` -> `FocusedPoint`: RMS at its smallest, Strehl at
  its highest (another place with strong astigmatism; `brightest_place`, shared with `c.far_field`), `shift_mm` from the RMS one (bow,
  tilt). Nothing traced: `c.reference_sphere.carried` gives the wave that a trace to the moved plane would (1e-9 waves; `PupilWave.refocused` is
  near enough for small moves only); 4 ms, some 16 with the search (Strehl < 0.8); none over
  `SEARCHED_UP_TO_RMS_WAVES`, whose memory would have no end. `OS.ignore_field_curvature` (None: where a mirror scans) is
  read only through `ignores_field_curvature(state)` (an `EvaluatedState`: by its whole design). The compute functions read it, so
  sweep, scan map, RMS spot, report, tools and Bench follow; `wavefront_results.judge_waves` gives each point its own focus
  (`WaveQuality.shift_mm`, `at_own_foci`), and light far from any focus (`out_of_focus`) keeps the plane's numbers. PSF, MTF, Zernike and OPD stay on the
  plane. Comparisons: one way for all (`r.comparison_metrics.judged_alike`). Tests: `test_own_focus` `test_own_focus_curves` `test_tolerance_own_focus`.
- In the searches (#646): `Light.flat_field` <- request `flat_field` (tube lens True; scan lens, relay False; form row `focal_plane_row`,
  searches saved before: flat). `fast_trace` and `even_focus` then share no plane between angles; `searched_design.judge_in_focus` ->
  `strehl` at own foci, `strehl_on_flat_plane`, `bow_mm`. `set_light` puts the choice on the state, so builds and bench judge alike.
  `c.focal_bow`: a bow in um at the sample (15 mm objective, 200 mm tube lens, water), large over `LARGE_BOW_UM`. `focal_sheet` -> `FocalSheet`:
  the same for results on the bench (`.sheet`), by `sample_scale`: what is on the bench (objective, tube lens behind the evaluation plane by
  n / NA^2, a next scan mirror), the rest assumed. An unmarked ideal lens in an objective's place counts as one (`_unmarked_objective`, #648). Where a mirror scans it is there however the design is judged (`is_counted`); `note` is
  empty for a small one that counts. The sweep looks at `OTHER_SIDE` of the axis too (tilt). `ToleranceAdvice.bow_at_sample_90_um`. Not so
  judged: `c.lens_swap`, `c.gap_trials` (one flat plane). Request `largest_bow_um` (scan lens, relay): `scan_lens_task.light_for_bow` traces with one plane, so that
  `over_bow_waves` sees each angle's focus before `even_focus`; the check drops what is over (`is_over`). Relay: in 1/mm of wavefront
  curvature (`RelayMeasures.bow_per_mm`, `parallel_at_sample_um`). Tests: `test_search_own_focus` `test_largest_bow`.
- `c.far_field` (#596): the PSF of light that leaves parallel (`wavefront.leaves_parallel`), as an angle. `compute_psf` hands it
  the traced wave: `fill_far_field` -> `PsfResult.far_field` (`FarField`: µrad, Airy angle, `airy_half_widths_urad` (x, y: an ellipse with a cylinder), FWHM
  along x and y (NaN under Strehl 0.1), `strehl_refocused`, `rms_refocused_waves`, `vergence_x_dioptres`, `vergence_y_dioptres`); None for light with an image. The sizes in µm stay empty unless `focal_length_mm` (a
  perfect lens behind) is asked for; that raises for light with an image. Strehl over the sweep's points
  (`strehl(over_quadrature=True)`), so it is the sweep's to 1e-7. The light as it is, divergence in; refocused = the brightest
  focus of the perfect lens (`_brightest_moves`, from the smallest RMS error, `_smallest_rms_moves`; searched only where that leaves
  < 0.8; with a cylinder one focus for x and one for y), shown where it differs by over `REFOCUSED_DIFFERENCE` (0.01). Drawn through `picture_scale`
  (panel, report: µm or µrad / mrad), read by `far_field_text` (via `plot_geometry.psf_text`). Some 60 ms, 100 with the search.
- `c.strehl_bound` (#551): `strehl_upper_bound` of a wave too steep for the PSF: 2 x (most light in any 3 x 3 squares of
  side one (equivalent) Airy radius) / 0.838, at most 1; `bound_text` "≈ 0 (< 0.01)" or "< 0.03"; `bound_note`. An estimate:
  checked against fine FFT PSFs of 7 aberrations 0.5 to 16 waves RMS, open and obstructed pupils (estimate 0.87 to 60 x the
  Strehl where that is > 0.001), not a theorem (docstring). Not Marechal: a line focus has 0.013 at 4 waves RMS. MPD129-G01
  at 1 deg: bound 0.0006 (Zemax Strehl 0.000). Tolerancing's Strehl still NaN where too steep.
- `c.cut_pupil_quadrature` (#298): `with_cut_quadrature` gives a CUT pupil's wave its own points (`lit_nodes`: 144 spokes
  from the middle of the light, the edge found along each, 12 Gauss-Legendre points per lit stretch) in the same
  `PupilWave.quadrature`, so a sliver cut moves the RMS by a sliver. Call it after `with_quadrature`: a cut the grid's rays
  miss but the quadrature's hit (no `light_box`) gets its points here too (#530). Used by the sweep, the wavefront autofocus and
  tolerancing (about 13 ms a cut field, 45 ms more with spider vanes: `VANED_SPOKES` = 433, no factor in common with 2, 3, 4 or 6
  vanes, but tolerancing passes `vaned_spokes=CUT_SPOKES`; `earlier` = waves of the same light with only the IP elsewhere, whose points are kept);
  `compute_psf` and the map use the edge rays.

- `c.wavefront_map`: `compute_wavefront_map` (selected fld, 65-grid of `trace_wavefronts`,
  OPD from the chief ray, nothing removed from the map, as Zemax; P-V, RMS about the mean (piston removed),
  RMS without tilt) and
  `compute_opd_fan` (each fld wavelength, 101-ray y and x fans via
  `wavefront.trace_pupil_points`). Collimated output: against a plane wave at the exit pupil
  (`wavefront._on_exit_pupil`, #509; the RMS, Strehl ratio and Zernike terms too). OM wrappers (at the
  EP); GUI `g.wavefront_panels` (`OpdFanPanel`, `WavefrontMapPanel`, #346); report
  `r.aberration_report`.

- `c.zernike` (#504): `compute_zernike` -> `ZernikeResult` (selected fld, Noll 1-21, RMS-normalised =
  Zemax "Zernike Standard"; even j cos, odd j sin, theta from pupil x to y). Same OPD and reference as
  `c.wavefront_map` (tilt, defocus left in; plane wave for a collimated output). Coefficients are the
  projections over `c.pupil_quadrature`'s points (exact there; unweighted by the beam profile);
  `residual_rms_waves` is what 21 terms miss, and terms 2-21 plus residual add to `rms_waves` (about
  the mean). Refused (`unavailable_reason`) unless the pupil is a whole disc: any ray of the 33-grid cut
  (`some_rays_cut`: vignetting, apertures, obstructions, vanes), a cylinder, `has_no_jumps` false, a
  light guide, quadrature rays lost; a beam cut only to the shape of a scanner's face says so (`SCANNER_FACE_REASON`, #532). Own polynomials (`zernike_values`), checked against OL's
  `ZernikeNoll` in `test_zernike`. OM `compute_zernike`; GUI `g.wavefront_panels.ZernikePanel`; report
  `r.aberration_report.zernike_card` (`PLOT_KINDS` "zernike", "zernike_triangle"); `Bench.zernike`,
  MCP `get_zernike`. In `NOT_FOR_LIGHT_GUIDE`, `NOT_FOR_CYLINDERS`, `NOT_FOR_AFOCAL_PHANTOM`.

- Report only for now (#229, Rob's choice), no panel, no OM wrapper (`r.aberration_report`
  calls them on the OS; `PLOT_KINDS` gives them to scripts and agents):
  - `c.seidel`: `compute_seidel` -> `SeidelResult` (per lens surface S1-S5, CL, CT in mm,
    Zemax's signs (S1-S5 Welford's too; CL, CT minus Welford's); `sums`, `wavefront_coefficients_waves` W040 = S1/8 ..., `waves_by_surface`, `to_dict()` for agents (#323); `lens_notes` + `scale_note` (and `lens_brief_notes` + `brief_scale_note`, a few words for the GUI panel): one line when a paraxial lens with aberrations is read scaled (beam fills < 98 % of it or largest field != its full field: W040 x rho^4, W131 x rho^3 H, ...); its H = `aberrated_lens.paraxial_field_slope` / tan(full field), as the trace; `field_angle_at_element_deg` for `c.aberrated_lens_fit`; no note for a lens with every term 0). `Bench.seidel` / `get_seidel` (scripting.md). From OL's
    `optic.aberrations.third_order()` on `build_optic_for_beam` or `build_optic_for_object` with the largest
    fld as full field and every fld wavelength added; OL's sums are minus Welford's, so turned
    round (`test_seidel`: S4 = H^2 c dn/(n n'), CL = h^2 phi/V, W040 = rim OPD at paraxial
    focus). OL's marginal ray is positive at the stop, Welford's at the entrance pupil: through a
    stop that images the pupil inverted (behind an intermediate image) S2, S5 and CT
    (`ODD_IN_MARGINAL_RAY`) are turned round (`_marginal_ray_starts_below_axis`; Zemax's sums on
    evaluation_plane_stop_behind). An even asphere's r^4 term A4 is in OL's sums from 0.7.0 (#237; RC added it
    before): 8 A4 dn h^p hbar^q in S1, S2, S3, S5 (p,q = 4,0; 3,1; 2,2; 1,3) (`test_seidel` against Zemax's per-surface table on AL2550G, both ways round). Stop: OL's is the filled stop, its aperture the part the flds fill (`filled_radius_mm`, so S1 goes as `stop_fill_fraction`^4, #573), else first lens front; the bench's own chief ray (#503) comes from
    `c.seidel_chief_ray`: `chief_ray_crossing` = where the largest fld's chief ray crosses the axis (beam: SP -
    offset / tan angle, so SP itself with no offset, `pivot_z_mm` where set; object point: first lens; scanner in
    front: the mirror; filled stop: OL's), `ChiefRayShift` (first surface, field scale, shift Q) puts it into
    every row by the stop-shift formulas, after the mirror / ideal rows, before the dialled terms (they take the
    shifted chief ray) and the sign turn. S1, CL never change; S4 only with the field scale, which keeps the
    shifted chief ray at the field's angle where the marginal ray has a slope in front (a vergent beam, #539).
    The EP is the crossing: where OL's marginal ray is below the axis there (a beam through a focus on the way to
    the lens) `pupil_below_axis` turns S2, S5, CT, in place of `_marginal_ray_starts_below_axis`. Left out, a line in `SeidelResult.field_notes`:
    offset across the lean, offset with every fld on the axis, flds of other pivots than the largest's, a pivot
    at the beam's own focus. Vignetting factors ignored. A beam with vergence is described at the first lens
    (`_paraxial_system` takes `field_launch.beam_at_first_lens`, #539: width x |1 - V d|, vergence V / (1 - V d));
    one focused on the lens is refused (`FOCUS_ON_LENS_REASON`). `test_seidel_chief_ray`: Welford's thin lens
    shifted by hand (also with conjugate factor C for converging, diverging and through-focus beams), a real stop at
    the pivot (1e-9, vergent beams too), traced fans and chief ray (2 %, W040 too for vergent beams), Zemax. Given a design
    cut at the EP (#249) the rows and sums are those of the surfaces in front of it, the rays, stop
    and pupil the whole design's (`SeidelResult.evaluation_plane`, `surfaces_in_front`). Refused:
    a datasheet objective or black box in front of the EP, or anywhere with no EP (a box has no surfaces; one behind the EP is allowed, #276), afocal output. An ideal lens has its own row (#232, `_put_ideal_lens_terms`, named after it): S1-S5 = 0 (OL traces it as n' tan u' = n tan u - y/f, linear in tangents, so it images every plane perfectly at any conjugate and stop; OL's own row would treat it as a flat refracting surface with a stray S5, 50x too large behind a singlet), colour from the media either side, CL = h (dn' u' - dn u), CT = h (dn' ubar' - dn ubar) (`ideal_lens_colour_terms`; 0 in air); `test_seidel_ideal_lens` against traced fans (W040/W131/W220/W222 within 4 %), the traced chief ray's distortion (1 %) and the focus shift in water. A paraxial lens with aberrations (#323): `_put_aberrated_lens_terms` adds its dialled terms through the paraxial rays (`c.aberrated_lens.seidel_terms_mm`, optics.md) to that row. A curved mirror on the axis is not refused (#381): `_put_curved_mirror_terms` makes its row (named after it) Welford's terms of a reflecting surface (n' = -n, slopes behind it turned over) plus its conic's, from the unfolded paraxial rays, no colour (`_curved_mirror_terms`; unfolding changes no other row); `test_curved_mirror` against the textbook S1 and coma, the stop shift and OL's sums for its folded mirror. An off-axis parabola is refused (`OFF_AXIS_MIRROR_REASON`). Rows: lens surfaces and curved mirrors (flat mirrors and
    apertures add nothing, so fold-mirror invariance holds).
  - `c.encircled_energy`: `compute_encircled_energy`: diffraction (PSF on a square grid,
    ring-averaged, integrated 2 pi r I dr, over the whole PSF by Parseval, `PupilWave.psf_total_over_peak_mm2`),
    geometric (same rays' landing points, `PupilWave.image_mm`), limit = the same pupil
    unaberrated, summed the same way on every image, on and off the axis (`_diffraction_limit`, #577): uniform over
    direction cosine (ray weight J), so the Airy curve on the axis (0.002) and an elliptical one off it; as lit for a hole
    or a cylinder; past `widest_without_aliasing_mm` what is outside falls as 1 / r; the Airy curve only for rays
    lost inside the pupil with no obstruction (TIR). Zemax's "Diff. Limit" is the axis's at every field.
    Rings through a cubic spline, and the far square adds only what lies beyond the near one: 0.002 from closed
    forms (0.006, and 0.03 at 20 Airy radii, before). Report and plots only, never while dragging: +50 ms a flat field (45 -> 90), 0.4 s where too steep (129 rays across).
  - `c.telecentricity`: `compute_incident_angles` -> `IncidentAngleResult`: selected fld swung
    0 to max (`swung_to_angle`), chief and pupil y = +-1 rays, angle to the image surface's
    normal in the meridional plane, against chief ray image height.
- `c.beam_crossing`: `compute_beam_crossing` -> `BeamCrossingResult` (#57): for beams at two or
  more angles leaving collimated, the selected fld swung from 0, each beam centre as a line behind
  the lenses: crossing z against angle, movement on any plane, plane of least movement, and for
  two lenses or asms how far the planes are from a 4f relay's focal points (`PlaneOffset`).
  Report only (`r.crossing_report`); no panel or script access yet.
- `c.sine_lens` `give_sine_condition`: `PlacedLens.sine_condition`, an ideal lens (`is_paraxial`) that obeys the sine condition: height =
  f sin(angle), so the light's own wavefront error reaches the focus unchanged at any f-number. Made by `placement.make_ideal_objective`
  (no tool places one); project key `sine_condition`, written only where true; one way only; ZMX: written as PARAXIAL, and said.
  `both_ways` (project key `both_ways`, `placement.make_ideal_relay_lens`, `FourierLens`): the same for light from either side at any
  vergence, heights taken in its focal planes; two make an exact relay, and it may be met twice (#605).
- `c.ideal_lens_path`: WORKAROUND for OL #1248: `path_correction(state, optic, lights, groups)` puts right
  the traced rays' optical paths at paraxial lenses, used by `trace_wavefronts` only (`optiland_fix.md`):
  the line integral of the change in optical direction cosines across the lens, along the straight line
  from the lens's axis point (the beam's middle if the beam does not cover it) to the ray, from a
  Chebyshev polynomial fit (`SlopeFit`) of the slopes the rays arrive with whose degree is the lowest that
  follows them to `SLOPE_TOLERANCE_MM`, at most `POLYNOMIAL_DEGREE` = 16 (= Zemax's OPD mode 1, #217, #233);
  with the media's indices either side (#188). The fit is to RaCr's own rays (`SAMPLING_RINGS` = 12 hexapolar
  rings across each field's whole pupil, traced by `slope_fits`, which leaves `optic.surfaces` holding
  those rays), kept per design and field (`REMEMBERED_FITS`, key = repr of the state): a ray's phase does
  not depend on the other rays traced with it, so a fan alone gives the phase it has in the full set (#233).
  Zemax's rule is known (module docstring) and not copied, on purpose: up to 0.02 waves rms apart off axis,
  0.22 behind a badly aberrated singlet (#510, #511; log 261222).
- Image in a medium (#188): `SpotResult.numerical_aperture` is n' sin(theta') (`image_index`,
  from `c.media.image_index`), so Airy radius 0.61 lambda / NA; `depth_of_focus_mm` n' lambda /
  NA^2. EFL (`system_summary`) and f-number use 1/power: OL's `f2` / n'.
- NA of a spot and of a wave, one rule (#546): per section n' x half the spread (ptp) of the
  direction cosines across x (y) of the light through, the larger being the NA
  (`spot_from_rays`, `PupilWave.numerical_aperture`); not the largest angle to the mean
  direction (larger for lopsided light: a polygonal scanner face, an opening crossed off-centre;
  the spots' Airy radius was up to 7 % off the PSF's). Rays short of the light's edge are scaled
  out to it by pupil width (`spots._apertures_out_to`, with `SpotResult.pupil_extent`, the box
  of the launch points through): a face-only cut to the face's rim (`_with_face_apertures`), a
  rim cut to the light box (`FittedTrace.box`; `_fitted_spot`, also when the fit is not kept),
  an obstruction-only cut side by side (`_with_obstructed_apertures`): a side whose rays through
  reach `pupil_fit.REACHES_RIM` (cos 10 deg, the outer ring's next point from the extreme) goes
  to the rim (vanes stop the extreme rays but leave the rim lit), any other (plates keeping the
  light off the rim) to the edge the shadow rays found (`ShadowRays.light_extent`, the lit
  stretches' far ends: no trace more) when settled, else the light box (`FoundLight.box`, only
  where that section could set the NA, `_could_set_aperture`); while dragging nothing is
  searched: the outermost ray through, up to a ring short (Airy radius up to 2.3 % large on
  the Newtonian with two plates). Whether only obstructions cut a spot is `trace_fast`'s
  `only_obstructed` (its drawn rays all through the rims, seen through obstructions), the same
  on the drag and settled paths. Every spot pattern passes `pupil_points` (`trace_fast`, the
  colour spot, RMS vs field, focal rays, `trace_spot`), so their Airy radii are the spot diagram's.
  A wave on a box grid goes to `light_box` (undoing `FIT_MARGIN`), its sides beyond
  `REACHES_RIM` to the rim where no rim stopped a ray (`rays_stopped` False). A Gaussian light's radius (fill factor) follows the same rule: half the
  larger spread of `gaussian_radii`, scaled out likewise. Spot and PSF agree to 0.1 % for scanner
  faces, openings, vanes and plates, both within the light box's placing of a hand-worked edge
  (0.25 % on a round opening's widest point; `test_cut_beam_airy_radius`). Where a rim cuts an
  off-axis beam whose cosines are not near proportional to the pupil coordinates, or whose
  extreme lies at a corner of the light off the box's sides, the spot's box scaling errs by up to
  1 % (Parabolic scan engine fields 0 and 4: +0.7 % / -0.7 % against the PSF; fold_clipping_mirror
  0.3 %); the PSF stays within 0.3 % of a dense grid. Near-collimated outputs: the NA is the
  residual aberration's angular spread, so the Airy radius there means little (the PSF refuses).
- Airy ring (#477): `airy_ring(state, spot)` -> `AiryRing` (half widths x, y): a circle of
  `airy_radius`, or with a cylinder an ellipse of 0.61 lambda / NA per section
  (`SpotResult.numerical_aperture_x/_y`); None if a section is parallel. Spot plots draw it;
  status bar, report and `get_summary` give both half widths; the header and comparisons judge
  the RMS against its `mean_radius_mm` (`report_header.airy_scale`). Through-focus and RMS vs
  field draw no Airy line with a cylinder (`single_airy_radius` None).

- `c.polychromatic`: one fld at every wavelength of the design, equal power each (#89):
  `compute_polychromatic_spot` -> `PolychromaticSpotResult` (rays about their common centroid,
  lateral colour), `compute_focal_shift` -> `FocalShiftResult` (`real_focus_mm` of
  `c.focal_rays` along the wavelengths), `compute_polychromatic_mtf` ->
  `PolychromaticMtfResult`: `c.mtf.mtf_of_waves` over all wavelengths, phases at one point, so
  lateral colour counts; with one wavelength it is `compute_mtf` (agrees with OL's `FFTMTF` to
  0.01 on axis, `test_mtf`). Report
  `r.polychromatic_figures` only: the window has no Colour tab (#347).

- `c.image_simulation` (#125): a picture as the design images it, geometric, on demand. One radius is traced and
  turned round the axis, so a tilted plate in converging light or an OAP is refused (`ONE_SIDED_REASON`,
  `_one_sided_shift_mm`: central rays from 16 directions, turned back, over 1 % of the image's width apart); a
  plate in parallel light is not.
  `prepare_image_simulation` -> `ImagePlan` traces one radius of a flat scene (tangents of
  angles for beams, mm for an object) at each colour (`default_wavelengths_nm`: C, d, F, or the
  design's), lit as the selected fld (centred, no vergence, beams pivoting at a filled stop, else
  where the design's beams pivot: `pivot_z_mm`, else the SP, as `zmx_export.file_pivot_z_mm`, #582;
  the limiting aperture filled if the fld overfills it); `render_image` (arrays only, so it can run in
  a thread; progress and stop) interpolates and rotates each ray's landing point and adds up
  light (linear; pictures are sRGB: `to_light`, `to_srgb`). Pupil places stay fixed as the cell
  turns round the axis (each radius is traced from a polar pupil grid, `_pupil_grid`): turning
  them with it drew rings far from focus. Shading: ray blocking, plus
  `c.vignetting.light_from_scene` for the aperture the scene fills (a filled stop, else a beam's
  own, #582; an object point's: the stop or first lens filled). `chessboard`, `load_picture` (EXIF
  orientation; large pictures shrunk; also takes a name of `BUILT_IN_PICTURES`, the photographs
  in `c/pictures/`, package data). GUI
  `g.image_simulation_window`; plot `r.image_figures`. Frame = box round the picture's image, no
  margin for blur (as Optiland's; Rob 261222). An image landing upside down is turned half a turn
  (`turned_upright`; round system, so never mirrored); no note (Rob: obvious). Both front ends
  show it with no axes (Rob 261222); the title gives its size and pixel in mm and µm. Both draw the picture on the image's pixel
  count (`ImageSimulationResult.shown_source`, #538: else any lens looks soft), and say whether the RMS spot is under a pixel
  (the window in a note): the selected fld's (`analysis.trace_spot`, the status bar's) and the largest in the picture, colours together
  (`_widest_rms_mm`; the axis alone would deny blurred corners). Not in the report (too slow to keep live).
  Follows the EP (#249): `prepare_image_simulation` cuts the design (`evaluated_state`); a copy of a
  cut design must be made with `_replaced` (changes `whole_design` too, which aims the light);
  `ImageSimulationResult.evaluation_plane` is the caption. `scene_lighting` (the selected fld as a
  scene lights it; an obstruction's shadow is not taken for a field wider than the aperture, #379, nor what a rectangle cuts: only a round aperture is filled, #23)
  and `add_light` are shared with the star pictures.

- `c.image_shadows` (#392): what an obstruction that is not round about the axis, or a fold mirror or a
  rectangular lens, window or aperture (#23, `_rectangles_cut_light`) that cuts light, stops in the picture. The radii are traced past them (`shadows_recorded`: `ObstructionShadow`,
  `MirrorOutline`, `RectangleEdges`, `TiltedPlateEdges`, where each ray crosses them), the crossing is turned with the ray, and only then tested
  (`open_share`: the share of the ray's patch of the beam that gets past, so that thin vanes do not ripple an even
  picture). Any other design keeps the plain trace. Checked against `star_field.trace_stars`, which
  assumes no symmetry. A new element that only blocks light and is not round needs a `Shadow` of its own.

- `c.star_field` (#379): `compute_star_field` -> `StarFieldResult`: `synthetic_stars` (fixed seed,
  nine placed at the middle, corners and edges) at infinity, each star traced by itself
  (`trace_stars`, beams at angle x and y filling the aperture, keeping the scene beam's pivot
  with `c.fields.pivoted`, #582, `RAYS_PER_STAR` at C, d, F), so
  vanes, offsets, clipping folds and cylinders count (no symmetry assumed, unlike
  `c.image_simulation`). Geometric. Each star's image drawn enlarged about its centre
  (`magnification`, automatic from the largest blur); light = beam area across its direction that
  gets through. Default width `default_width_deg`: the farthest fld, or with all on the axis
  `half_light_angle_deg` (vignetting takes half). `star_field_reason` (cheap rules).
- `c.star_test` (#379): `compute_star_test` -> `StarTestResult` of `StarTestFrame`s: the star on
  the axis (and the selected fld's angle if off it), from `trace_wavefronts` at `PUPIL_SAMPLES`
  (401, so 1 mm vanes on 200 mm are resolved; the PSF tab's 65 are not), steps in waves of
  defocus about the on-axis best focus (`t N` added to the phases, as `focus_parabola`), summed
  as a matrix Fourier transform with the wavelets' cosines fitted as even steps (a note if the
  rest could exceed 0.1 wave). `StarTestFrame.shown`: linear out of focus, log in focus (spikes).
  GUI `g.star_panels` ("Stars" and "Star test" tabs, Wavefront stage, on a thread, only with a telescope instrument on the bench:
  `instruments.has_telescope`; `Bench.star_field`/`star_test` and the agents' tools work on any bench); report
  `r.star_figures` (`PLOT_KINDS` only, not a card).
- `c.eyepiece_view` (#417): the eyepiece and the pupil. `eyepiece_setup` (cheap: magnification,
  true and apparent field from the first telescope with an eyepiece), `eyepiece_view_reason`
  (`availability`'s "eyepiece_view"; none with a light guide, a cylindrical lens). `telescope_pupil` traces the on-axis pupil once
  (`trace_wavefronts`, 129 across, `vane_shares`, R G B; against a plane wave where
  collimated) -> `TelescopePupil` (amplitudes, errors in waves, `field_at` any wavelength).
- `c.sky_picture` (#417): `render_stars` -> `SkyPicture` (rows x columns, north up, east left):
  each `SkyStar` the matrix Fourier transform of the pupil times the seeing's phase; coarse
  pixels sub-sampled and summed, fine pixels from one grid 0.2 lambda/D apart (all stars,
  wavelengths, instants added) Lanczos-interpolated once per colour; `BAND` without seeing;
  pupil binned 2x2 when r0 allows (`_binning`); light 1 = the brightest star's peak with no
  seeing (`reference_peak`), or with seeing the long-exposure blur's peak if lower (`seeing_peak`);
  `shown` (`screen_bytes`: 8-bit by an sRGB table, for frames) stretches brightness, keeps the stars' own colour (smoothed over the seeing or
  the Airy rings; faded below `COLOURLESS_BELOW`), the colour of speckles and rings only for
  really bright stars (`chromatic_detail`, magnitude 0 to 1), sky grey inside the field stop, black beyond. Checks: transform's dark
  ring 1.22 lambda/D, drawn Airy profile to 0.4 %, Rayleigh dip 73.5 % (one wavelength).
- `c.sky_picture.render_object` (#417): an extended object (rows x columns x colour) blurred by
  FFT convolution with one image of a star at the middle (`_light`), seeing's frame included; 1 =
  its brightest pixel; `stretch` gentler (`jupiter_view.JUPITER_STRETCH`), `chromatic_detail` 0.
- `c.jupiter` (#417): `jupiter_now(when)` / `jupiter_at(jde)` -> `JupiterNow` (distance, semi-
  diameter, DE, axis position angle P, magnitude, `moons`: `MoonNow` x, y in Jupiter radii,
  `hidden_by`, `crossing`, `shadow`). Meeus ch. 43/44 low accuracy; P from Standish elements +
  IAU pole; TT = UTC + `TT_MINUS_UTC_S`. `sky_offset_arcsec` / `jovian_xy`; `disc_light`: drawn
  belts (`BELTS`), flattening, limb darkening, the Great Red Spot at `red_spot_longitude_deg`
  (`red_spot_track()`: a `RedSpotTrack`, `STORED_RED_SPOT` until `use_red_spot_track` gets a
  fetched one) under `central_meridian_deg` (System II).
  Checks: Meeus 44.a moons, 43.a omega 2, 43.b DE and P.
- `raycrafter.red_spot_fetch` (#417): `fetch_red_spot_track` asks IMCCE's JGRS (JUPOS) for the
  Red Spot's longitude today and in 30 days (the drift); None offline, never raises. Called by
  `g.eyepiece_view_panel` on a thread when Jupiter is first shown, and by
  `scripts/update_red_spot.py` at releases (rewrites `STORED_RED_SPOT`).
- `c.jupiter_view` (#417): `jupiter_object` (disc supersampled, scaled to its magnitude; shadows;
  moons as discs, a sub-pixel moon fills its pixel at its surface brightness), `moon_notes`,
  `view_extent_arcsec` (auto zoom to the farthest moon).
- `c.eyepiece_sky` (#417): `compute_eyepiece_view(state, target, pickering, zoom, pixels,
  aspect, frame, cache)` -> `EyepieceViewResult` (`corner_lines`, `summary`); `EyepieceViewCache`
  keeps the pupil, seeing and Jupiter's unblurred picture (`bodies`: frames reuse it; up to 1 s
  zoomed in) (thread-safe); target `JUPITER` (`when`, default now to the minute; result
  `when` in the corner); zoom 1 = whole field on the shorter side, None =
  auto (`AUTO_SPAN`, `AUTO_LEAST_AIRY`). GUI `g.eyepiece_view_panel`.
- `c.seeing` (#417): Pickering grade -> seeing (`PICKERING_SEEING_ARCSEC`, 127 mm reading) -> r0
  with von Kármán L0 25 m (Tokovinin's FWHM); `PhaseScreen` (Fourier, about L0 wide, bilinear);
  `Seeing`: `LAYERS` (ground and 8 km, own winds; off-axis stars see the high layer shifted),
  `path_nm(x, y, time, angle)`; a frame is the mean of `SUB_EXPOSURES` (6) across
  `EYE_INTEGRATION_S` (0.05 s); high layer 20 m/s.
- `c.double_stars` (#417): `DOUBLE_STARS` (WDS last measures, orbits at 2026.9 for movers;
  sources per `Component`), `DoubleStar.sky_stars` centred on `centre_on`; `separation_lines`
  ("A–B 34.3″", in the corner via `EyepieceViewResult.separations`).

## Fold mirrors (#157)
A mirror (`PlacedMirror`) bends nothing and is traced as a tilted flat air surface that only clips,
so with one that clips nothing every result equals the bench without it
(`test_fold_mirror_analyses` checks every read-only tool and every plot). Rules:
- Distances are along the path (z). What the light does behind the last lens is seen from that
  lens, not from a mirror after it: `OS.last_back_z_ignoring_mirrors` (focus test, PSF
  `focus_ratio`, through-focus window, focal rays, overlays' working distance and virtual pupils);
  likewise `OS.first_surface_z_ignoring_mirrors` (overlays, image simulation's pivot). Where the
  image plane may go still counts the mirror (`OS.last_back_z`, `focusing.behind_last_element_z`):
  `focusing.focus_z` refuses a focus in front of a mirror.
- A clip is not rotationally symmetric. `c.image_simulation` (one traced radius, rotated) lays
  the outline over the rays after the turn (`c.image_shadows`) where a mirror clips any of the light, found with
  16 directions round the axis, mirrors in and out (`_mirrors_cut_light`). The transmitted beam (`c.transmitted_beam`: f-number) is found from
  72 lines (144 directions) where a mirror, or a rectangular lens, window or aperture or a tilted plate (#23, no cylinder on the bench), clips (within 0.1 %; the f-number from the circle of the same area); a
  bench with none keeps the one fan. The MTF has the true pupil, so tangential and sagittal swap
  with the turn (and a pivot at a mirror, #169, counts).

- `c.focal_links` looks through mirrors (`_past_mirrors`): a gap label is on the gap in front of
  the plane. `c.key_planes.foci` skips mirrors.
- Orientation: with an odd number of mirrors the real image is mirrored; results stay in unfolded
  axes and say so with `c.fold_path.image_orientation_text` (nothing for an even number): figures
  (`draw_named_plot` footnote, `ORIENTED_PLOTS`), report subtitles (`with_orientation`),
  `image_orientation` key of the tools, `ImageSimulationResult.image_orientation`, tab tooltips.
- Transmission and dispersion notes say mirrors are perfect and add no GDD.

## Scanning mirrors part way along the path (#375)
Flds are scan positions (`c.scanners`). Every launch gives rays their flds' scan angles
(`field_launch.give_scan_angles`), so single-fld analyses trace the selected fld's scan; sweeps
"against fld angle" are against the **fast** scanner's optical angle (`scanners.fast_number`: the
the user's choice or `automatic_fast_number`, bench.md; #451 stage 4): `fields.swung_to_angle`
turns it (`scanners.with_swept_angle`, others kept), `fields.chief_ray_angle_deg` returns it.
Rules:
- The plane a sweep moves in is `scanners.sweep_direction` (the scanner's turn, unfolded; y
  otherwise). Field curvature swaps the x/y fans when it is nearer x; beam crossing measures the
  centre along it and pivots on the fast scanner (`beam_crossing._pivot`). `focusing.scanner_image_z`
  stays the first scanner on the path.
- Distortion with scanners: grid of the fast and slow scanners' angles (`scanners.slow_number`: the first other than the fast; u rows, v columns, each
  along its direction, the scan square; one scanner: a (n, 1) line); ideal = f proj(u) d1 +
  f proj(v) d2, scale along d1 (`distortion._ScanGrid`). Galvo-pair pincushion is the result.
- Footprint 2D grid: fast x slow scanner; none with one scanner. Back aperture walk = #136:
  two mirrors a gap apart, and a laser off the middle of the mirror (the fld's `offset_mm` /
  `offset_x_mm`: (f2/f1) h (1/cos a - 1) in the scan plane, none along the pivot).
- Axis names (#388): the sweep results (rms, vignetting, wavefront, field curvature,
  distortion) carry `angle_label` = `scanners.sweep_angle_label` ("scan angle (deg)" for a
  scanned fld, else "field angle (deg)"); GUI panels, report figures and charts draw it.
- Vignetting's relative illumination: the side step tilts the beam across the scan about the
  fast scanner by tan(step) cos(scan) (exact for a beam meeting it along the axis).
- Refused: image simulation and star pictures (`scanners.IMAGE_SIMULATION_REASON`), distortion of
  object points. Seidel with the fast scanner behind a lens (`scanner_behind_lens`): `seidel_chief_ray.ChiefRayShift`
  turns OL's chief ray into the scanned beam's (0 before the scanner; height 0, slope tan(scan angle) as it
  leaves it) by the stop-shift formulas (#388); refused only with the scanner at a focus.
- `test_scan_analyses` checks each sweep against the equivalent design (beams tilted about the
  mirror's centre, source plane there) and that every single-fld analysis uses the scan.

## Obstructions: an annular pupil (#374)

An obstruction (bench.md `c.obstructions`) blocks the middle of the beam. Checked against the
annular pupil's closed forms on an ideal lens (`test_obstruction_analyses`): MTF (O'Neill) and
encircled energy (Mahajan) at eps 0.3 and 0.5 within 0.01, light through 1 - eps^2 less the vanes'
strips, Strehl 1 (normalised to the same pupil unaberrated), peak per watt launched
(1 - eps^2)^2 of the unobstructed within 2%, RMS wavefront of W040 over the annulus. Rules:
- Reference rays are not stopped by it (optics.md `trace_reference_rays`); the light is.
- Weighted pupil sums (wavefront RMS, PSF) need no change: a blocked ray has no weight. The
  spot's do (#410): its rays are laid out round the shadow (`c.shadow_quadrature`). Interpolated pupils must not fill the hole (`pupil_density.grid_holes`), only when the
  design has an obstruction (`has_obstructions`): rays lost inside the pupil for another reason
  (TIR, a non-convex cut) are filled in as before. EE limit: the Airy curve of the NA, uniformly
  lit; with an obstruction's hole, the PSF of the pupil as lit (vignetting, apodisation) unaberrated.
- `c.image_simulation` lays an obstruction over its rays after the turn unless every one is a centred disc with no
  vanes (`obstructions.all_round_about_axis`, `c.image_shadows`); `c.star_field` traces each star and needs no such
  rule. The PSF tab's grid (65 rays across) and the MTF's (129, finer for a thin ring) weigh thin vanes into their cells
  (`c.vane_shares`, #413); the PSF picture (5 Airy radii) is too narrow for the spikes
  (`wavefront.VANES_PSF_NOTE` points to the Star test); `c.star_test` traces 401. A ray fan along a vane runs just beside it
  (`c.ray_fan_vanes`, #394).

## Selected fld vs all flds
Spot, SV and detector: every fld. Through-focus, MTF, ray fan, field curvature, f-number,
autofocus: the selected fld (`OS.selected_field`). Footprint (the "Field of view" tab) and RMS
against angle: the selected fld is swept; the footprint shows every fld too. The footprint
diagram: every fld, no sweep.

## Beam profile (#133)
Every ray average or share takes `c.beam_profile.ray_weights`; a spot's rays take
`SpotPupil.weights` (that times the area each ray stands for, `c.spot_pupil`); `c.field_sweep`'s
back aperture result also carries `mirror_share` (power off the scanners against angle),
drawn with `plot_geometry.power_curves`. The Airy radius is the uniform-pupil one; with
Gaussian light (`beam_profile.is_gaussian`) what shows it shows the *equivalent Airy radius*,
`beam_profile.airy_scale(F)` (= `equivalent_airy_ratio(F)`, cached; 1 for uniform light, F None)
times it, F being the fill factor of the light that gets through, not the design's (#506):
`SpotResult.light_fill_factor` / `PupilWave.light_fill_factor` (`light_fill_factor`: 1 / the light's radius in 1/e^2 radii,
measured from the traced rays as the NA is; `gaussian_radii`), under its own name (`airy_name(airy_note(state))`; a result's `airy_note` is
"equivalent" or ""). `spots.airy_ring` / `single_airy_radius` and the results' `airy_radius_um`
carry the scale (also `c.polychromatic`, `c.wavefront_results`, `c.encircled_energy`); PSF
windows (`PupilWave.airy_radius_mm`), the RMS-over-Airy indicators (`r.report_header`,
`r.comparison_metrics`) and the lesson pictures stay uniform. Labels: `figures.note_airy`,
`analysis_panels.show_airy_note`. Agent results keep `airy_radius_um` (the scaled value) and
add `airy_radius_name`.

## How to add an analysis
1. Result dataclass + `compute_x(state)` in `c.analysis` (or a new `c.<name>` if large, like
   `c.distortion`). Reuse `trace_fast` rays where possible; avoid extra traces.
2. Test against a known value (paraxial formula, Zemax number, or OL).
3. If it means nothing for some designs: a rule in `c.availability`, an `unavailable_reason`
   in the result, and its tab in `MW.update_tab_availability`.
4. OM wrapper (bench.md). GUI panel on the slow path (gui.md). Report figure + explanation
   (report3d.md). `DesignTools`/`Bench` access (scripting.md). The footprint diagram (#238) is
   the worked example: `c.footprint_diagram`, `OM.compute_footprint_diagram`,
   `g.footprint_diagram_panel` (a Field-stage tab, `g.analysis_modes`; drawn from `MW.plot_updates`),
   `figures.PLOT_KINDS` + `r.footprint_figures` + a card and an `EXPLANATIONS` entry in
   `r.html_report`, `ct.sweep_tools.get_footprint_diagram`, `Bench.footprint_diagram`.
- `c.scan_map` (#645): `compute_scan_map(state, points=5)` -> `ScanMapResult`: Strehl ratio, bound, RMS, lit and cut over both scan angles, the selected fld's beam and
  wavelength, its own even grid from one end of each scan to the other (not the design's flds). `map_scanners` (cheap): the fast scanner and the first that moves the beam in another direction, None if none:
  then no map. `one_way_reason` (#652): two or more that turn but all the same way; the tab is then there and says it. All cells traced together (`scan_grid`), then `wavefront_results.judge_waves`, so a row is the curve's values; the lit cell nearest the middle decides image or collimated.
  Takes the design itself or cut off: `evaluated_state` first, `evaluation_plane` says so (figures: `figures.add_evaluation_caption`). `same_map_field_index`: the first fld with the same map, so that the window
  does not work it out again for another position. `judge_waves` traces steep flds again `FINE_FIELDS_AT_ONCE` at a time and drops their waves once judged (`_judge_some`): memory does not grow with the grid.
  `compute_scan_map_both_ways` (#647; 9 x 9, as Rob finds 5 x 5 too coarse in a report; comparisons stay at 5 x 5): as the bench is judged and with curvature and tilt counted the other way (None if no focus), with `sources`; for the web report's tick box only (page JSON: `maps`, `box`).
- `c.scanned_judge` (#627): THE judge of a scanned bench, for searches that change one (#650): `judge_scan(state, points=5)` -> `ScanQuality`. What is not known counts as BAD (a Strehl bound as 0: it can rise as the
  light gets worse; `worst_rms_waves` tells two such apart). `worst_strehl`, `sheet`: the map's, at the evaluation plane. `light_through`: least share of the BEAM at any place, with what the first face cuts off
  (`launched_power_share`). `walks` (`BeamWalk`): on each later scan mirror, then the objective (`focal_bow.objective_lenses`, or a marked open aperture), from where the beam is at rest; `share` of its width THAT way,
  4 standard deviations (the 1/e^2 width of a Gaussian; the traced rim is 1.5 times that). `rooms`: to the nearest other part, not a pair's other mirror. Every scanner that turns is turned (`places_of_scan`).
  Left to the caller: focus first (else a cliff to 0), and make light a LIMIT (cutting it raises the Strehl ratio). Refuses `fields_fill_stop`. `why_light_is_lost`: shared by tube, scan and relay searches. Tests: unit `test_scanned_judge`.
- `c.thin_lens_note`: `thin_lens_note(state, waves)`, the note (first of the PSF's, curve's and map's notes; `thin_lens_note` on the last two) where the last lens is a strong ideal thin one that hides aberrations (tangent law: each step of the error x cos^3; mean under 0.97, RMS over 0.03 waves). Beams only; not for `sine_condition` lenses or datasheet objectives, which it recommends.
- `c.error_sources` (#647): `error_sources(wave)` -> {"astigmatism": RMS waves, ...} of a wave with points (`wavefront_results.with_points`), moved to where it is judged (`carried`): Zernike kinds made independent over the
  light there is (QR over `nodes`), so their squares add up to `rms_waves`^2, cut or Gaussian too; = `zernike`'s terms for a whole uniform pupil only. `source_lines`: the largest three, for the hover.
  Also what every picture of it says: `cell_text`, `is_marked`, `cell_colour` (`palette.QUALITY_SCALE`, light = good; Strehl always 0 to 1), `ink_on` (4.5:1), `cell_value_lines`, `title_text`. Front ends: `Bench.scan_map`, `get_scan_map`,
  `g.scan_map_panel`, `r.scan_map_report`. Tests: unit `test_scan_map`, gui `test_scan_map_panel`.

## Rules and pitfalls
- **The PSF and MTF of a curved image are on its tangent plane at P, not the plane across the axis (#570).**
  `PupilWave.tangent` (`c.tangent_plane.TangentPlane`, set in `_trace_lights` from `image_surface.image_normal`
  at the chief ray's point) holds the unit normal n and the axes e1 = unit(x - (x.n)n), e2 = n x e1 (= unit(y -
  (y.n)n) where n has no x or no y part). `psf_cosines`, `mtf_cosines` and `ray_cosines` (the rays' own) are the
  waves' (L, M, N) dotted with them; `intensity(x, y)` and `psf_centre_mm` are offsets along them; the MTF's
  lateral-colour shift is moved onto them too (`TangentPlane.offsets`, in `mtf_pupil.resampled_pupil`). A frequency along
  the tilt scales by k = cos(chief ray, normal) / cos(chief ray, z) (the sagittal one by 1); N of the obliquity
  weights is along the normal. `tangent` is None for a flat image and for P at a bowl's vertex (gradient exactly 0):
  every result is then untouched, bit for bit. `numerical_aperture` / the Airy radius are the larger spread of
  `ray_cosines` on the plane (#574): a round cone of half angle theta spans n' sin(theta) across the tilt and
  n' sin(theta) cos(beta) along it (beta: chief ray to normal), so it is the across one, as before, unless the beam
  is wider along the tilt. The encircled-energy limit is the same pupil unaberrated, summed on the plane, as on a
  flat image (#577), not the Airy curve of one NA: the perfect lens's spot is an ellipse (0.16 below the Airy curve
  at 17 deg on a 60 mm bowl, 0.03 on a flat image).
  Not on it, deliberately: `without_tilt` and the RMS (a plane fit,
  unchanged by it), and `star_test` (frames on planes across the axis, defocused along z: it drops `tangent`). Where the rays land (`image_mm`, x and y on the
  surface) goes onto the plane with `tangent_plane.on_plane_mm` (distances along the tilt 1 / n_z longer: 0.1 % for a
  few degrees, 4.6 % at 17) wherever it sits beside the PSF or MTF: the geometric MTF (one plane for all wavelengths,
  `geometric_mtf._landed_mm`), the geometric encircled energy and `strehl_upper_bound`. A new analysis that sums the
  pupil's plane waves over the image must use `psf_cosines` / `mtf_cosines`, not `cosine_l/m`; one that measures
  distances between landing points, `on_plane_mm`.
- **The spot of a cut beam is approximate while dragged, exact once settled (#412).** `trace_fast(exact_lit_pupil=False)`
  (the GUI's redraw while `MainWindow.is_dragging`) measures cut spots as before #410/#412 (`quickly_refit_spots`: the
  fitted pattern for the selected fld only (the others keep their pattern, Rob 261224: 290 -> 75 ms a frame with nine scan points through black boxes; with a cylinder or rectangle on the bench `_plain_grid_spot` at `DRAGGED_GRID_SAMPLES` measures it: the ellipse leaves the corners out, 12-19 % small), or the rings for a spot only obstructions cut, or only an OAP stop's rim inside its filled disc,
  `c.pupil_fit.cut_only_inside_oap_stop`, #406; up to about 1 % off, no grid traced), at dev's drag cost. Its pupil probes aim with
  `aiming.WHILE_DRAGGING` (#447); the exact route never does.
  The window may also ask for no search at all (`trace_fast(spots_within_s=)`, `g.redraw_budget`): cut spots then keep
  their pattern and `FastTrace.spots_held_back` says so; `g.exact_spots` measures them.
  The redraw on release, and every other caller (Bench, report, scripting, agent tools), uses the default `True`: the
  lit-pupil rays of `c.shadow_quadrature`. Never show or export a number from the drag route as final.
- **Measuring rays are not light to draw (#414).** A spot's measuring rays (`~SpotResult.drawn`) may have
  negative `weight` (`c.shadow_quadrature` takes vanes' shadows off that way): use them only in sums weighted by
  `weight` (centroid, RMS, focus). A weighted mean square of distances is taken about the centroid and rooted by
  `beam_profile.root_of_mean_square` (#423: a point spot's came out just below zero, NaN; within
  `ROUNDING_MEAN_SQUARE_MM2` it is 0, beyond that NaN; `measured_spot` keeps no rays that could give it). Plot, count or histogram only the drawn rays (`drawn_position_*`).
- **A vignetted ray fan is not compared with Zemax's at its low end (#258).** Zemax draws a fan
  point only if its ray and the one before it (0.02 lower in the pupil) both get through, so its
  window loses its first open point; RayCrafter's `compute_ray_fan` window is the true one.
  Never move a rim or the aiming to close that gap: the same rays are stopped as in Zemax and the
  fan errors agree (`test_ray_fan_zemax_window`).
- **The evaluation plane** (#245, bench.md `c.evaluation_plane`): spot, through-focus, focus rays,
  PSF, MTF, ray fan, field of view, quality/field, field curvature, distortion, colour,
  vignetting, availability, wavefront map, OPD fan, and the report's encircled energy and angle of
  incidence are given `evaluated_state(state)` (the design cut off at the EP, whose `image_z` is
  the EP) by the front end; they need no code of their own for it. Detector, footprint diagram,
  back aperture, f-number, the summary's first-order values (EFL, BFL, magnification) and collimation readout stay on the whole design; the summary's spot sizes, Airy radii and chief rays follow the EP (#282, `Bench.summary`). Image
  simulation takes `evaluated_state` itself (`prepare_image_simulation`; every front end follows,
  #249), and Seidel is given it by `draw_named_plot` ("seidel" is in `EVALUATION_PLANE_PLOTS`; the
  report's own card stays at the IP): see the log 261205. An analysis must not read the IP of a design except through its `image_z` (a
  new one: check it on `cut_off`), nor re-derive the stop except via `c.stop.aimed_stop`.
- RMS wavefront and map statistics over a cut pupil are integrated with the edge of the light in its
  place (#261): never sum a cut field's rays as equal cells (a grid cell the rim cuts counts whole or
  not at all, and where the wavefront is steepest that moved the RMS 0.6 to 1.6 % at 65 rays across,
  unsteadily with the grid; refining 65 -> 1025 needed 16x the rays). A new consumer of `rms_waves` or
  the map gets it through `PupilWave.nodes`; it is traced only on request (`edge_rays`), 0.15 to 0.2 s a
  cut field, so not in sweeps or tolerancing (`with_cut_quadrature` there, #298, #530). Not applied where the wavefront jumps from ray to ray
  (`is_smooth_between_rays`: twinkle_collection), where a linear wavefront between rays is wrong.
- RMS wavefront over an uncut pupil is integrated at polar Gauss-Legendre points, never summed over the PSF's
  grid (#271): the grid's RMS was 1.0 to 1.5 % short at 33 across, 0.15 % at 129, 0.02 % at 513 (the rim's staircase and
  trapezoid error, 1/N^2), where 12 x 36 points agree with 48 x 160 to 1e-5 (1e-8 on the default bench) and with Zemax's operand. A new consumer of the
  RMS gets it through `PupilWave.nodes` / `rms_waves` after `with_quadrature` (on a collimated output, after
  `against_plane_wave`, which carries the quadrature along). It adds 1 to 10 % to the sweep (100mm_TL_asphere, 11 angles: 0.744 -> 0.751 s; `test_the_gui_path_stays_within_its_time_budget` asserts the one extra trace of 432 rays and prints the times). Every wavefront best focus uses the same nodes (#275): `PupilWave.focus_parabola` (variance against the plane's shift, from `nodes`) is the one place; `best_focus_offset_mm`
  (wavefront autofocus, `c.focusing`, traces with `quadrature=True`) and `c.tolerancing`'s refocus, `rms_waves` and focal surface all call it; both add `with_cut_quadrature` for a cut pupil (#298, #530), and a jumpy one keeps the grid in both. Not in the tolerancing's gap search (`SEARCH_PUPIL_SAMPLES`, 1 to 2 % is enough to find a minimum) and the sweep's Strehl ratio is over the same points (#571, next entry). Cost: wavefront autofocus 5 to 23 ms -> 8 to 35 ms; a tolerancing build 10 to 15 % more (see the log).
- The field sweep's Strehl ratio is the PSF's peak summed over the SAME polar points as the RMS, not over the 33-across grid
  (#571, evaluation #275): `PupilWave.strehl(over_quadrature=True)`, called by `compute_wavefront_vs_field` and `c.tolerancing._measured`. The grid's sum was
  short by 0.0044 of 0.208 (keplerian_telescope_no_eye: 0.2036 at 33 across, 0.2068/0.2075/0.2077/0.2080 at 65/129/257/513: the
  edge's staircase falls off only about as 1/N) and on the evaluation's designs by 0.002 to 0.011 at Strehl 0.2 to 1; the 432 points give 0.2080,
  within 5.5e-4 of the 513 grid on 8 of 9 designs checked at 5 angles (asphere_ACL2520U 1.4e-3 at one angle, where a 24 x 72 sum agrees with the 12 x 36 to 2e-4). The first (coarse) look for the peak keeps the grid, the closer looks sum the points, so the peak
  is found as before. Each point's weight is its amplitude x sqrt(J / N) x its share of the area, as a ray of the grid (`psf_ray_weights`,
  #236; J and N of `psf_cosines`, the wavelets' (#580) on a curved image's tangent plane (#570), as the grid's), J from the points alone (`pupil_quadrature.polar_jacobian`: the polynomial through a diameter's 2 x 12 points (a spoke and its
  opposite, Chebyshev-like: noise x hundreds; through one side's 12 it was x 1e5 and nonsense beyond 16 rings), Fourier series round the ring; exact to 1e-13 on a smooth map). Only where `PupilWave.can_sum_strehl_over_quadrature`: the points there (polar, or a cut pupil's), no vane weighed in
  (`open_share`), and the wavefront (tilt out) changes by at most `LARGEST_QUADRATURE_STEP_WAVES` (0.4) between neighbouring points of a
  ring or a spoke (a cut pupil's: `largest_step_between_stretches`): a sum over so few points aliases from half a wave (0.0021 off at 0.49, 0.01 to 0.1 beyond, 0.5 = pi per point),
  where the grid is the better sum and stays. Not the PSF (65 across: #570 and the PSF default are separate; on a cut pupil up to 0.003 low). A CUT pupil (evaluation #275) sums the points of
  `c.cut_pupil_quadrature` (`PupilWave.quadrature_per_stretch` > 0, `quadrature.row` = each point's number), J from `pupil_quadrature.fitted_jacobian` (degree 8 in x and y, least squares, up to a factor):
  within 0.0003 of 257 or 513 across on 9 designs, where the 33 grid was up to 0.008 off. Rejected:
  raising `SWEEP_PUPIL_SAMPLES` (129 still 5e-4 low, 513 needed for 1e-4, 16 x the rays and the sweep's time of 0.07 s at 65 across
  becomes 0.7 s at 257 on keplerian_telescope_no_eye).
- `c.wavefront` uses its own rays, so offsets, a filled stop and vignetting count (OL's wavefront
  ignores them, #10). Only the `opd` is OL's, corrected for paraxial lenses
  (`c.ideal_lens_path`). Checked against OL on axis, theory, and SMOD4.5 against Zemax.
- Phases are about the exit-pupil reference sphere, as Zemax's OPD (#199; #219 had found it for
  the RMS wavefront number): per ray 1e-7 waves against Zemax's rays_at_image.csv `opd` (minus
  the path) on the fold designs, 1e-5 on an object under a coverslip (virtual pupil). The plane-wave
  phase (infinite radius) is wrong by s^2 / 2 R for a ray s from the chief ray: 0.1 wave and an
  MTF off by 0.1 for a 50 um spot with R = 39 mm. The pupil is the paraxial one, found from the
  chief ray as launched (`exit_pupil_distance_mm`; for a beam, with its offset removed in y and x:
  a galvo's `offset_x_mm` once gave 0.9 mm for the scan lens's -753 mm, #210). A tilted plate moves
  the axis ray off the axis, and turns it with another medium behind: Zemax's pupil is still where the two real
  rays cross in z (plate_tilt_in_water 123.165 mm, not 127.52 with the plate straight, #542). Do not
  use `compute_annotations`' exit pupil for it: where no stop is chosen that aims the chief ray
  at the first lens's centre, not along the beam as launched (fold_SMOD45: 0.16 mm against Zemax's
  76.35, which is the beam's own chief ray; the exported ZMX has its stop at the beam's pivot).
  A scanned field's pupil is the image of the fast scanner at every scan position, as in the overlays and the
  Seidel sums, wherever the source stands (0.1.6 review; before, a field at rest had the source plane's image).
  With the scanners stopped it is the source plane's again, as in the exported file's Zemax run.
  The RMS wavefront's cosines stay the rays' own. The PSF (#198) and the MTF (#558) lay the pupil
  in the wavelets' cosines, h / R: Fresnel's integral from the sphere, exact where the rays give the
  light on it. Checks: an exact scalar propagation (angular spectrum, 4096^2) 0.0005 (f/50 7 mm
  beyond focus) and 0.007 (stopped_down_beam_focus, Fresnel number 8.9), the rays' own 0.037 and
  0.12; Zemax's Huygens MTF (mtf_far_from_focus_f50) 0.0093; the transform of Zemax's Huygens PSF
  of fold_periscope 2 deg within 0.003 from 10 cycles/mm (rays' own: 0.035). Zemax's FFT MTF
  follows the rays' own (h / f'): fold_one_up 2 deg is 0.095 from it, against 0.012 before.
- The sphere the PSF, Strehl, MTF and EE sum from (`c.summed_sphere.summed_radius_mm`, #558) is the exit
  pupil's, however near the focus: a beam's (or filled stop's) sharp edge is there. An object point's cone has
  none there: if narrower at the pupil than leaving the last focusing element that is no window (both RMS), and
  not cut by the rim of the first one, whose image the pupil is (`first_lens_cuts`), the sphere
  goes through that element's back, and `PupilWave.wavelet_phase_mm` holds the phases on it (empty: they are
  `phase_mm`; sums use `summed_phase_mm`). RMS, OPD, map and fans keep `phase_mm`, Zemax's. Cosines and phases must
  be of the same sphere: mixing them put the MTF 0.54 off. A window just behind the object is enough to put the
  pupil at the focus (the chief rays go through the first element's middle). Rays that miss the sphere:
  `misses_sphere`, not `is_resolved` (geometric MTF, no PSF), as on planes beside it; cylinders: plane waves.
  An aberrated beam under some 20 zones is right to 0.02 to 0.25 of the peak only: no choice of sphere does better.
  Not modelled, but said in a note (`c.rim_diffraction`, #581): light cut by a rim far from that sphere, whose own
  diffraction is then left out. MTF up to 0.03 off and Strehl ratio 0.015 in designs of 35 to 50 zones (fold_periscope
  2 deg, shown by Zemax's POP), 0.07 and 0.12 at worst in a sweep; more with fewer: a beam a later lens's rim cuts with the pupil close to the focus (2.8
  zones: 0.17 of the peak off in a test), an aperture elsewhere that cuts a cone (0.05 to 0.16). Neither modelled
  nor said: a field lens next to the image as the last lens.
  `ChiefRay` carries radius and zero phase to added rays (edge, quadrature).
- A ray whose line misses the sphere (pupil nearer the IP than the light is wide, e.g. a relay
  imaging its stop on the IP) gets no sphere term at all, not the plane across it: that is
  Zemax's OPD to 0.001 waves per ray (relay_custom_spha, twinkle_collection 0-8 deg; rays that
  meet the sphere get the near crossing, to 0.001 waves as well). That leaves a step of about R in
  the wavefront (twinkle_collection: up to 1700 waves, Zemax's map has it too): Zemax's definition,
  kept. Its RMS then depends on the sampling, see the 261205 log entry (#235). A chief ray blocked
  by an aperture is still the reference, as Zemax's (per ray 0.003 waves at twinkle_collection
  +-10 deg); the mean of the rays through is used only if the chief ray misses a surface.
- A beam with a pivot (`BeamField.pivot_z_mm`, ZMX import) has its pupil found with the pivot
  honoured (`fields.pivoted` in `c.overlays._slightly_off_axis`): the chief ray crosses the axis
  at the pivot, so the exit pupil is the image of it. Without that the pupil of relay_custom_spha
  was 93 mm off (Zemax: on the IP) and its RMS wavefront 139 waves against 7.6.
- No refusal of the wavefront for "image plane far from any focus" (#218): the reference sphere
  is defined wherever the IP is. Refuse the PSF only for a wavefront the
  rays cannot follow (`PupilWave.is_resolved`), and say which.
- Two tilt conventions, both Zemax's RMS wavefront (centroid) operand (field scan, Detailed Fields):
  with an image the plane is fitted in the rays' cosines (reference sphere re-centred); a collimated
  output (`against_plane_wave`, `tilt_in_pupil`) has no image and Zemax's tilt is a plane in the
  normalised pupil coordinates. Measured on the evaluation (#243): cosines match the operand to 0.15 %
  on AL7560, ACL2520U, Edmund67248, Galilean and Keplerian telescopes with eye, ideal_lens_behind_aberrated_singlet,
  pupil coordinates are 1.5 to 8 % off there; the collimated Keplerian is the reverse (positions on the plane
  +1.1 %, pupil -0.17 %). Pupil coordinates everywhere was built and rejected: five scoreboard rows went
  from partial to fail. The evaluation's "Zemax Wavefront Map RMS" fits a pupil plane to Zemax's map
  itself (the evaluation's own code), as Zemax's Zernike listing does: not the operand.
  Do not fit tilt anywhere else; call `without_tilt` (`psf_centre_mm` alone fits the wavelets' cosines).
- Weights: the RMS wavefront (mean, tilt fit, spread: `without_tilt`, `rms_waves`, `nodes`, the map's statistics, and
  `best_focus_offset_mm`, which minimises that RMS, and the tolerancing's refocus parabola:
  both are `PupilWave.focus_parabola`) counts each ray by its AMPLITUDE (`PupilWave.amplitude`, sqrt of
  brightness), as Zemax's RMS wavefront does (#244). The amplitude-weighted variance is also Marechal's for a PSF that
  sums amplitudes: by brightness, the refocus of an underfilled Gaussian beam on LA1050-A missed the Strehl peak by 55 um
  (0.821 against 0.862). The PSF, Strehl, MTF, encircled energy and the RMS spot count the light itself (brightness or
  `psf_ray_weights`). A uniform beam has amplitude 1: every weighting is the same, bit for bit.
- Collimated output: phases are on a plane across the chief ray (the mean direction of the rays
  if it is blocked), not across their mean direction: Zemax's reference, and the mean direction
  moves with the field's own aberration (keplerian_telescope_no_eye RMS 1 % high, #219).
- Sums over a wavefront's rays assume equal area of pupil per ray (PSF, RMS, tilt fit); the box
  grid keeps that. Each ray's brightness is that of its place in the whole pupil. The chief ray
  (pupil 0, 0) is always traced as the reference; if it is blocked, the reference is the mean of
  the rays through (the centre of the light), as before.
- Ask `absorption_range_nm` before a glass's `k`: Optiland has no data for CaF2 and MgF2.
- Optiland gives BK7 the data of N-BK7 (also FD10): results say so in their notes.
- After the last surface rays are straight lines: move them to another plane with
  position + slope * offset instead of re-tracing (through-focus; autofocus is `c.focusing`, bench.md).
- A fraction of the light needs equal-area pupil sampling (`c.detector.pupil_points`). A
  spot's numbers come from its quadrature rays only (`SpotPupil.weights`; drawn rays weigh 0);
  draw `SpotResult.x`/`y` or `drawn_position_x`/`_y`, never all of `position_*`. Extents (beam
  diameter, view ranges, NA) use all rays: only the drawn rim ray reaches r = 1. Six rings
  still resolve a cut beam coarsely (either pattern, up to ~30% on a cut cone).
- The spot diagram centres each fld on its own centroid (`SpotResult.x`/`y`;
  `spot_view_half_width_um`); true positions are `position_x`/`position_y` (the detector plot
  draws true positions).
- Rays come from `ray_launch.launch_fields`, so they fill the stop when asked to: never assume
  where a ray starts. Launch many flds in one call (field curvature does: one trace). With a
  filled stop the MTF, like every wavefront, is of the rays as launched.
- A finite object's rays (`launch_from_point`, #220) are even in height at the entrance pupil,
  not in sin(theta): (px, py) means a place in the pupil, as in Zemax. So ray weights, spot
  rings, wavefront grids and fans (all in pupil coordinates) need nothing; never read a ray's
  direction cosines as if they were NA times (px, py) (image-side NA is measured from rays,
  `SpotResult.numerical_aperture`).
- The MTF comes from `trace_wavefronts`, so offsets, pivots before the first lens, mirrors, cut
  cones (#142) and the beam profile count (#174); it costs about 65 ms on the default bench
  (OL's `FFTMTF` took 19): slow path only. `compute_mtf` must not use OL's `FFTMTF` again.
- Zemax's FFT MTF is not the MTF of the pupil in direction cosines (#199). Fast aspheres
  (`asphere_ACL2520U`, asphere_Edmund67248, asphere_AL7560, asphere_AL2550G), and
  fold_SMOD45 off axis, differ from it by 0.005 to 0.06 although RMS wavefront and Strehl agree.
  Run on RayCrafter's own wavefront, the autocorrelation of the rays on their grid in the
  entrance pupil (257 across, shift in grid steps, frequency scaled by the cosines' extent, so
  linear in the cosines) reproduces Zemax's curve to 0.002 to 0.005 (Edmund 1 deg 0.018 / 0.022
  -> 0.004 / 0.002; ACL2520U 0 deg 0.020 -> 0.004). So the difference is Zemax's own
  assumption (pupil index linear in l, m), not the grid size, padding, wavelength, apodization or
  the PSF direction. Neither is exact: a direct sum of the rays' plane waves, PSF then FFT (the
  Debye sum, 51k rays), is nearer RayCrafter's than Zemax's on ACL2520U 1 deg and about as far from
  both on SMOD 10 deg. Do not adopt the index-linear form (it loses the direction cosines that make
  tilted fields, mirrors and cut pupils right). The resampled pupil IS weighted by the area
  each ray covers in (l, m) since #236 (it conserves energy; against Zemax's FFT MTF an ideal
  lens at f/0.6 on axis then differs by 0.09, because Zemax's pupil is even in index: see the
  rule below and the log).
- The pupil's amplitude conserves energy (#236): the rays of the grid carry equal light, so
  per unit (l, m) the amplitude is J^-1/2 (J = |d(l, m) / d(px, py)|), and the PSF sums the
  rays with sqrt(J) while the MTF lays the pupil J^-1/2 on an even (l, m) grid: the same pupil,
  so MTF = |FT(PSF)| (`test_pupil_density`). J is that of the cosines the pupil is laid out in: on the
  reference sphere the sphere's own, never the rays' (#580: the light per cell then goes as
  J_rays / J_sphere; a lens with 1.5 waves of W040 over 68 Fresnel zones had its MTF 0.04 too low,
  `test_sphere_pupil_weight`). It matters only where J varies: an ideal (tangent
  law) lens at NA 0.64 (J over 2.8x), not a sine-condition lens or low NA. Do not give the rays
  equal amplitude again (that is 1 / J in (l, m), Zemax's Huygens) nor the pupil an even
  brightness (Zemax's FFT MTF): neither conserves energy. Neither Zemax MTF is then a reference
  for such a lens. `OBLIQUITY_EXPONENT` stays 0: the scalar Debye integral's extra N^-1/2 is nearly
  cancelled by light being a vector wave (#583).
- Use only transmitted rays; no light -> empty/NaN result with `has_light` False, never a crash.
- Sweeping a fld through angles: `fields.swung_to_angle` (field curvature and `c.field_sweep`),
  so a beam pivots where it crosses SP, or at the filled stop. A fld may tilt in x too
  (`BeamField.angle_x_deg`, #210; swung along its lean); the footprint, distortion and vignetting
  grids set the x angle on a copy (`replace`).
- RMS spot radius is about each spot's own centroid (as the spot diagram). OL's own RMS-against-field
  analysis centres on the primary wavelength's chief ray, so adds coma shift and lateral colour;
  centred that way, SMOD4.5 agreed with OL to 4 digits (not clipped, 12 rings), and the
  footprint's max radius with Zemax (0.4736 mm at 10 deg).
- Distortion is radial and signed. OL's `GridDistortion` takes the unsigned vector difference,
  so differs a little (SMOD4.5 f-tan: 1.751% radial, 1.7337% OL's way, which RaCr's grid matches
  to 4 digits). Beams whose images all coincide (pivot imaged) give a reason, not a number.
- Distortion of an afocal output is on ray directions, not positions: the image plane of a
  relay is where the scanner is imaged, so chief rays of all angles land within 0.1 mm of the
  axis and a position-based number is noise (558 % for the 4f example). Zemax's grid
  distortion gives that same number in focal image space, and -0.2416 % with "Afocal Image
  Space" ticked, which RaCr's directions reproduce to 1e-6 % (`test_zemax_values`). The f-theta
  grid's corner is compared component by component (slope angles, as for beams on an image
  plane), so it differs from the curve along y by the angle's third-order term. (Superseded:
  for a collimated output the f-theta grid now holds slopes too, as the curve does, #211.)
- Field curvature is Zemax's, not a fan's best focus (#215): rays 1e-3 of the beam radius either
  side of the chief ray (y: tangential, x: sagittal); focus = where each pair crosses, along z from
  where the chief ray meets the IP. Blocked rays near the chief ray still count (Zemax's do not see
  apertures); a blocked chief ray gives NaN. An image in a medium: the shift is in air as Zemax
  quotes it (rays refracted out at the IP first: about 1/n of the distance in the medium). A fold mirror changes nothing (the path is straight
  here); Zemax's sign after an odd number of mirrors is turned by the evaluation repo.
- f-number needs an extra trace: never on the fast path during a drag.
- OL's wavefront quantities (OPD) are wrong off axis for ideal (paraxial) lenses (upstream
  bug; corrected by `c.ideal_lens_path`); field curvature ignores a ZMX stop pivot (#24).

## Log
In `log/analyses.md`: read it only before changing or reversing a decision; add new entries there.
