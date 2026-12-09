# analyses: what is computed from a traced design

## Scope
`c.analysis` `c.mtf` `c.distortion` `c.field_sweep` `c.collimation` `c.focal_rays` `c.overlays`
`c.glass_path` `c.transmission` `c.collection` `c.dispersion` `c.vignetting` `c.wavefront` `c.ideal_lens_path`
`c.polychromatic` `c.beam_crossing` `c.image_simulation` `c.focus_curves` `c.availability` `c.light_guide_image`
`c.pupil_fit` `c.rim_quadrature` `c.pupil_quadrature` `c.best_focus` `c.spot_pupil` `c.seidel` `c.wavefront_map`
`c.encircled_energy` `c.telecentricity` `c.pupil_density` `c.footprint_diagram` `c.tolerancing` `c.tolerance_analyses`
`c.tolerance_advice` `c.tissue_scattering` `c.ray_export` `c.scattered_collection` `c.scattered_rays_at` `c.scattered_paths`
`c.phantom_footprint`.
Tests: unit `test_collection` `test_black_box_transmission` `test_spot_weights` `test_pupil_fit` `test_physics` `test_fast_trace` `test_distortion` `test_field_sweep`
`test_back_aperture` `test_collimation` `test_focal_rays` `test_overlays` `test_glass` `test_vignetting` `test_wavefront`
`test_ray_fan_edges` `test_ray_fan_zemax_window` `test_ideal_lens_path` `test_media_analyses` `test_polychromatic` `test_beam_crossing` `test_image_simulation`
`test_availability` `test_tissue_scattering` `test_ray_export` `test_scattered_collection` `test_scattered_rays_at` `test_scattered_paths` `test_phantom_footprint` `test_mtf` `test_fold_mirror_analyses` `test_field_curvature` `test_seidel`
`test_wavefront_map` `test_wavefront_edge_rays` `test_rim_quadrature` `test_pupil_quadrature` `test_encircled_energy` `test_telecentricity` `test_psf_cut_beam` `test_pupil_density` `test_footprint_diagram` `test_tolerancing` (+ `tests/scan_lenses.py`, #252's scan lenses D and original) `test_tolerance_analyses`, integration `test_tolerance_run` (Monte Carlo, report); gui `test_report_3d` (distortion tab), `test_availability`. A new analysis needs a check against a known value (CLAUDE.md).

## Map
- `c.analysis`: result dataclasses (`SpotResult` `RayPaths` `SystemSummary` `FNumberResult`
  `DetectorLight` `FastTrace` `RayFanResult`; its `pupil` / `sagittal_pupil` are the window of the pupil a beam's vignetting factors
choose, as Zemax's plot, else -1 to 1) and
  functions of an OS: `trace_fast` (fast path: every fld's spot + SV rays
  (`OS.rays_per_field` of them) + summary and open-aperture sizes in one trace; with a ray
  count, each fld's light at the detector too), `compute_detector`,
  `compute_ray_fan` (against the chief ray even where an aperture blocks it; rays outside the image's clear opening left out, as in Zemax's fan, #228), `compute_f_number`, `rms_through_focus`,
  `airy_radius`, `transmitted`, `stop_clipped_by` (what cuts
  the on-axis light before the stop), `open_aperture_diameter_mm`.
- `c.spot_pupil` (#170): a spot's rays, `spot_pupil` -> `SpotPupil`: the drawn hexapolar
  ones (`SPOT_RINGS` = 6 by default, 127; `spot_pupil(rings)` for another count, e.g. 10 = 331 as Zemax;
  `Bench.spots(rings=)`, `trace_fast(spot_rings=)`; ring r has 6r points from angle 0, area 0) then Gauss-Legendre rings in r^2 (`quadrature_pupil`, 126),
  which alone give centroid, RMS and focus; `SpotPupil.weights` = brightness x area.
  `SpotResult.x`/`y` are the drawn rays; `position_*`, `slope_*`, `weight` all, `drawn` marks.
- `c.rim_quadrature`: `lit_triangles` -> `LitTriangles`: the lit part of a lattice cut by a rim as
  triangles with the crossings found on the lattice sides (#261; no ray tracing in it: `locate` is given).
- `c.pupil_fit`: `trace_fitted` -> `FittedTrace`: a pattern squeezed into the part of the pupil
  that gets through, found by two probe grids (#129) and a finer patch at each side of the box,
  to within about 0.5% of its radius (#197). `analysis.refit_sparse_spots` uses it for
  spots with any drawn ray stopped, `analysis.pattern_is_cut` (#4; fast trace, `trace_spot`,
  `c.polychromatic`, `c.field_sweep`, `c.focal_rays`), and `c.collimation` likewise. Gap
  optimisation still fits only below `MIN_SPOT_RAYS` (19) drawn rays.
  `find_light_box` -> `LightBox` is the probe alone: `c.wavefront` lays its grid over it (#174).
  `SpotResult.pattern_rays_through` counts the whole-beam pattern: use it to ask what is cut off.
- `c.mtf`: `compute_mtf(state, field_index)` -> `MtfResult` (#174): RaCr's own wavefronts
  (`trace_wavefronts`), the autocorrelation of the pupil on direction cosines (`_resampled_pupil`,
  `_transfer`; `mtf_of_waves` shares them with `c.polychromatic`); the pupil's amplitude is
  `PupilWave.cosine_amplitude` (energy conserving, #236); `limit_tangential` /
  `limit_sagittal` are the same pupil with no phase. Empty with an `unavailable_reason` (no light,
  collimated output, no image, too steep, too little light).
- `c.pupil_density` (#236): `cosine_jacobian` J = |d(l, m) / d(px, py)| of a wave's rays by
  finite differences on their grid (holes allowed); `psf_weight_factor` sqrt(J / N^e) (the factor on
  each ray in `PupilWave.intensity`, via `PupilWave.psf_ray_weights`), `cosine_amplitude_factor`
  (J N^e)^-1/2 (the MTF's pupil, `PupilWave.cosine_amplitude`); `OBLIQUITY_EXPONENT` is e (0).
  `PupilWave.psf_total_over_peak_mm2` is the Parseval integral `c.encircled_energy` divides by.
- `c.focus_curves`: `compute_through_focus` -> `ThroughFocusResult` (window spans the IP and
  the focus), `compute_field_curvature` -> `FieldCurvatureResult` (Zemax's definition, #215: the
  focus of four rays 0.001 of the beam radius beside each swung chief ray, Coddington, not a
  fan's best focus; see the log). Empty, with `unavailable_reason`, where there is no focus.
- `c.light_guide_image` (#330): the spot diagram of a light guide, the image of its whole core:
  `compute_core_image` (`OM.compute_core_image`, at the EP; 19 points evenly by area, a
  sunflower, `core_sample_points` via `collection.disc_points`, x every wavelength; slow path,
  ~0.15 s) and `core_image_from_spots` (the fast path's, from the guide's own 3 points, weighed by
  `guide_point_shares`: centre 1/2, each rim 1/4; also `core_light_by_wavelength`). `CoreImage`: drawn rays about the centroid, RMS
  radius. `g.analysis_panels.SpotPanel.show_core_image` draws it (no Airy disk).
  `compute_core_on_detector` (`OM.compute_core_on_detector`): the same points' light at the
  detector, per wavelength (`core_light_by_wavelength`, also the fast path's of the guide's own
  points); the Detector tab then names wavelengths, not flds (`DetectorPanel.show_result(names=)`).
- `c.availability`: the rules for when an analysis means nothing (#114), "" or a one-line
  reason: `focus_reason` (`focusing.real_focus_z`), `through_focus_reason`,
  `field_curvature_reason` (also needs a fld off axis), `psf_reason`, `mtf_reason` (collimated output only);
  `unavailable_reasons` greys out MW's tabs; with a light guide, every analysis of one fld
  (`NOT_FOR_LIGHT_GUIDE`, `light_guide_reason`, #330); the report, the agent tools, plots by
  name and the status bar follow the same rule (#331: report3d.md, scripting.md). `first_order`: focal lengths and f-number worth
  quoting (none if `is_nearly_afocal`), for the summary and the reports (#130).
  `has_afocal_output`: beams by `is_nearly_afocal`, object points by `images_at_infinity`
  (collimated, image > 10x the longest lens f from the last lens, #166); EFL still quoted.
- `c.distortion`: `compute_distortion` -> `DistortionResult`: grid distortion, and the curve
  against object height (finite object) or field angle (beams, against f-tan and f-theta, #48);
  traced by RaCr. With an afocal output (`c.availability.has_afocal_output`) the "image" is
  the slopes (or angles) of the leaving rays and the scale the angular magnification (#124);
  for a finite object imaged at infinity, slope against object height, scale 1/f (#166).
  Afocal f-theta is Zemax's tan(leaving angle) / (m * field angle) - 1, not the angle's (#211).

- `c.field_sweep`: `compute_footprint` -> `FootprintResult` (every fld's true spot on the IP;
  the selected fld scanned over +/- angle, and its chief ray over a grid of x and y angles (2D
  field of view, #108): field of view = chief ray's extent, #45 #78);
  `compute_rms_vs_field` -> `RmsVsFieldResult` (angle 0 to max, each wavelength of the flds,
  Airy radius, #46); `compute_back_aperture` -> `BackApertureResult` (`PlaneFootprint` of every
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
  aperture); texts and view size for window and report: `summary_lines`, `compact_summary_lines`,
  `headline_text`, `legend_label`, `view_half_width_mm`. On SMOD4.5 the back aperture's ray Y
  min -11.5586 and the image's max radius 0.4736 are Zemax's. GUI `g.footprint_diagram_panel`;
  report `r.footprint_figures`: the summary is fixed at the bottom right and `place_legend`
  measures the legend, trying each font size (largest first) with 1 to 4 columns and a narrower
  plot (`LEGEND_LAYOUTS`) until it clears the summary and the right edge (tested with 1-30 fields,
  one or three wavelengths). Fields are coloured by the design's rule (`c.field_colours`; default
  by wavelength, so one wavelength draws all in one colour, told apart by `FIELD_MARKERS`).
- `c.collimation`: `compute_collimation` -> `CollimationResult` for the selected fld: RMS
  divergence after the last lens (as `c.gap_optimisation`'s merit), diffraction angle, output
  and input diameter across the beam, angular magnification; `is_collimated` below 1 mrad (#39).
- `c.focal_rays`: `compute_focal_rays` -> `FocalRaysResult`: one fld's meridional fan at every
  wavelength of the design near the IP, as straight lines, with each best focus (`real_focus_mm`
  = `focusing.real_focus_z`, so it agrees with autofocus, #167); `focus_groups` = flds alike but
  for wavelength and colour (#82).
- `c.best_focus`: where straight rays have their smallest RMS, from positions and slopes:
  `best_focus_offset` (flat), `best_offset_on_image` (curved IP). Used by `c.focusing`,
  `c.focal_rays`, `c.focus_curves`, `c.key_planes`; its own module so they import no cycle.
- `c.overlays`: `exit_pupil_distance_mm` (the exit pupil from where a near-axis chief ray and the
  axis ray separate, so a misaligned build (#252) keeps it; for `c.wavefront`); `compute_annotations` -> `Annotations` (teaching overlays, #85): real chief and
  marginal rays (aimed through the stop), stop and paraxial pupils (near-axis rays' axis
  crossings), cardinal points (OL paraxial of the lenses alone) and lengths; groups `RAYS`
  `PUPILS` `CARDINAL` `LENGTHS`. Scan mirror on (#134): the rays are the mirror's beams, not aimed
  at the stop (`_rays_from_scan_mirror`: chief = the selected beam's middle, marginal = the top and
  bottom of the beam at rest), drawn from the face, with a note and no dashed carry to the pupils;
  the pupils and cardinal points stay the lenses' own. Wording in `r.explanations.TEACHING_EXPLANATIONS`.

- `c.glass_path`: `central_ray_path` -> `CentralRayPath`: the surfaces one fld's chief ray
  crosses and its path in each glass (one trace); glass data questions (`refractive_index`,
  `absorption_range_nm`, `dispersion_range_nm`, `has_dispersion_formula`,
  `formula_range_notes`). Absorption data are used only near their
  range (`transmission.ABSORPTION_MARGIN`); a material with no formula gives no GDD.
  `CentralRayPath.media`: the path in each filled gap (#188), SP gap from the SP crossing;
  `absorption_data` (water's k from Hale, `m.absorption_source`). `CentralRayPath.black_boxes`
  (#289): each box as `BlackBoxCrossing` (name, `Surrogate`, the ray on its input plane, from
  `BlackBoxInteraction.input_rays`); a box has no glass, so no pieces or surfaces.
- `c.transmission`: `compute_transmission` -> `TransmissionResult` (per surface, per glass, per
  lens, `notes`), `compute_transmission_spectrum` (#88). Coating reflectance:
  `l.catalog.CatalogEntry.coating_reflectance`, looked up by vendor and part number. Plots:
  `r.glass_figures`; report cards: `r.glass_report`; window: `g.glass_readout`, `g.glass_dialog`.
  Filled gaps: `TransmissionResult.media` (total includes them); `DispersionResult.media` likewise.
  A black box passes its measured whole-box value (`l.whitebox.BOX_TRANSMISSION`, `BoxTransmission`:
  table + source; only the Cousa, 0.86, #289), as `TransmissionResult.black_boxes` (`BlackBoxLoss`,
  in the total) and `TransmissionSpectrum.black_box` (cut to its range, NaN outside it for given
  wavelengths, like the GDD); the source is in `notes`. Any box without one -> NaN and
  `black_box_reason` (the whole design: a total without the box would mislead). `behind_element=`:
  boxes at or in front of it are not asked for (`c.collection`: a box in the objective need not have one).
- `c.collection` (#301): `compute_collection` -> `CollectionResult` ("Light delivered"): of the light the
  objective collects from the object field, the share reaching the detector (else the IP, inside its clear opening).
  Object = disc of radius of the farthest `ObjectPoint`, sunflower by area (`disc_points`); isotropic emitter, rays even
  in solid angle on a cap (`cap_directions`) a margin beyond the widest collected ray (`acceptance_cap_deg` probe;
  widened if the sampling collects at the cap's edge). Objective = elements up to the back aperture
  (`objective_element_index`), else the first element; collected = still going after its last surface. Rays leaving the
  objective are kept per objective (`_kept_result`, `KEPT_RESULTS`): a downstream edit traces only the rest
  (a reversed black box costs ~70 us/ray). Glass and coatings behind the objective multiply in from
  `compute_transmission` (central ray of the fld nearest the axis, `behind_element`); NaN -> geometric only,
  `transmission_included`. `REPLICATES` samplings, each turned and shifted at random (randomised QMC: a turn alone
  left a round system's on-axis field with an uncertainty of 0) -> `standard_error`; rays outside a black box's fit
  (`BlackBoxInteraction.outside_fit`): behind the objective a loss "<box> (outside the beam it was fitted to)"
  (`OUTSIDE_FIT`), in it `WavelengthCollection.outside_fit` and a note; per wavelength (`WavelengthCollection`, `losses` by element),
  headline = mean. `collected_of_all` (of 4 pi) is API-only. Front ends: `r.collection_report`, `g.collection_readout`,
  `r.comparison_metrics` row, `get_light_delivered`, `Bench.light_delivered`.
- `c.ray_export` (tissue-phantom plan WP2, #15 of 2p_tissue_phantom; Qt-free; tool `export_scattered_rays`, `Bench.export_scattered_rays`):
  `export_scattered_rays(state, phantom, emitter, path, format, where="tissue_top"|"oba", photons, seed)`: one Stage A run
  (one replicate, photons rounded up to a power of two) written with seed, phantom and emitter in the metadata; `oba` = the
  same run's rays after the objective's last surface (`phantom_objective_rays`), z from the OBA plane (`oba_z_mm` in the
  metadata; bench z in float32 lost the step back), `scatter_count` -1; `tissue_top` metadata adds `coverslip` (None
  for none) and `layers_above` (`ObjectiveTrace.top`). `checked_path`: suffix per `FORMAT_SUFFIXES`, folder
  exists, both before the Monte Carlo; an `OSError` becomes a `ValueError`.
  `write_escaped_photons(EscapedPhotons, path, format="npz"|"csv"|"zemax_dat", metadata, wavelength_nm, step_back_mm=1e-6)` writes the Stage A rays at the tissue top (x, y, z = 0 in mm, normalised L M N **in the tissue**, N > 0 up, nothing refracted); `read_escaped_photons(path)` -> `RayFile` (`.sdf` and `.dat` both read; identifier 1010 or 8675309). npz = arrays + `metadata_json`; csv = `# {json}` line + columns (`scatter_count` kept); `zemax_dat` = OpticStudio NSC Source File (binary, little-endian, layout confirmed by pyspeos, optical-automation and TM25RaySetTools): 208-byte header (identifier 1010, NbrRays, 100-byte description with the escaped fraction and "set Power", wavelength um, units MM = 4) then float32 x y z l m n flux (flux-only, 1/emitted W; no scatter_count). `.dat` rays are stepped back `step_back_mm` along their directions into the tissue (z < 0), so they cross the top in Zemax. Zemax side (WP6 Z2): OpticStudio ignores the header fluxes and wavelength and normalises per-ray flux, so set the source's Power to `metadata["zemax_source_power_w"]` (= `source_power_w`, the escaped share of 1 W) and Wavenumber to the phantom's; run with ray splitting OFF and Use Polarization OFF (Stage A already applied Fresnel/TIR at the top and the flat layers above). Still to check: Rob loads a file in OpticStudio.
- `c.tissue_scattering` (tissue-phantom plan WP1, issues #10 #11 of 2p_tissue_phantom; Qt-free, numpy + scipy Sobol,
  used by `c.scattered_collection`): Monte Carlo of photons in a scattering box (Stage A, before the collection optics).
  `escaping_photons(TissuePhantom, Emitter, photons, *, layers_above, seed, sampler, max_events)` ->
  `EscapedPhotons`: the photons that left by the top (`x_mm` `y_mm` from the box centre, `L` `M` `N` in the tissue,
  N > 0 up, `scatter_count`) and the fates (`fates`: `escaped_top` `lost_side` `lost_bottom` `absorbed` `event_cap`,
  summing to `emitted`; `reflected_back` counts returns from the top, including those then lost past the box edge, an event not a fate). Depth runs down from the
  top, `Emitter.depth_um` is the emitter's top face. Presets `ZINTER_2011_LS50`, `ZINTER_2011_LS75`, `ZINTER_2011_LS100`, `NON_SCATTERING`.
  Equal-weight photons: absorption is an event (`absorption_length_um`), so the escapers count as rays. Vectorised over
  photons with the active set compacted each event; `max_events` cap warns. Top surface: `through_layers` walks each
  photon through the flat layers above (`layers_above` = (n, thickness mm) from the tissue up, the last = medium in
  front of the objective, its thickness unused) as analogue MC: `fresnel_reflectance` (mean of s and p, 1 at TIR) at each
  face, incoherent; escaped on entering the last layer; light sent back re-enters the tissue shifted 2 x its downward
  runs (`LayersOutcome`; past the box edge -> `lost_side`), escaped `x_mm` `y_mm` shifted the same (a straight path then
  leaves where it did). TIR at the lowest index comes out of it (#32 of 2p_tissue_phantom: the coverslip's back face;
  one layer = the old single face, bit for bit). `TissuePhantom.fresnel` False drops only the partial
  reflection (faces reflect only at TIR) (Zemax: `fresnel=True` = splitting ON + Use Polarization ON, `fresnel=False` = splitting OFF + polarization OFF; splitting off with polarization on is not used; confirmed by Z1, 2p_tissue_phantom #32); sides and bottom lose photons
  (`box_mm` z = thickness gives a slab: `lost_bottom` is the transmittance). Sampling: `henyey_greenstein_cosine`
  (g = 0 limit), `scatter_direction` (MCML update, special case above `_NEAR_AXIS` = MCML's COSZERO), `free_path_mm`.
  Emission uses a scrambled Sobol (`Emitter` shape `box` / `disc`; `pencil` is the MCML test source, normal
  incidence), transport `default_rng`, both spawned from `seed`. Timing (5e5 photons, l_s 48.95 um, 10 mm box,
  Mac): about 3, 8 and 11 s at depths 0, 600 and 1200 um. Checked against van de Hulst (1980) Table 35 slab
  values R 0.09739, T 0.66096 (`test_mcml_slab_benchmark`).
- `c.scattered_collection` (WP3, 2p_tissue_phantom #17 #18; tool `get_scattered_collection`, `Bench.scattered_collection`, on the
  design's phantom and emitter, `c.phantom_settings`): Stage B.
  `compute_scattered_collection(state, phantom, emitter, depths_um, photons, replicates, seed)` -> `ScatteredCollection`
  (phantom and emitter passed in, not read from OS; `photons` = total per depth, each replicate rounded up to a power
  of two, `photons_per_replicate`). `tissue_top`: first window within `COVERSLIP_GAP_MM` of the SP = coverslip (top =
  its front); else top = SP (a farther window is noted, not a coverslip). `TissueTop.layers_above` (`_flat_layers`):
  coverslip else SP gap, then the leading windows' glass and the gaps behind them up to the objective's front, equal
  neighbours merged; under a coverslip a SP gap of another index than the tissue's (`tissue_top`'s `tissue_index`, beyond
  `TISSUE_INDEX_TOLERANCE`) comes first with no thickness, as `_launched` refracts into it; `_stage_a`'s key leaves out
  the last layer's thickness (moving the objective reuses Stage A). Stage A reflects at all their faces (#25 air behind a Cousa coverslip, #32 the glass/water face);
  Stage B traces them geometrically, so nothing counts twice. No coverslip: the SP gap's medium is the single layer
  (Rob 261208). SP gap = tissue (`source_gap_holds_tissue`: still `OS.source_gap_tissue`, the medium
  `set_tissue_phantom` put there; with none recorded, exactly `phantom_medium(phantom)`; never by index or kind) with no coverslip -> refused
  (`phantom_unavailable_reason`). `coverslip_element`. No back
  aperture marked -> `_with_objective` marks the first non-window element on a copy (never the coverslip), noted.
  Photons refracted (Snell) into the SP gap's medium, stepped back to the SP (as `_rays_through_reference`); lost before
  the objective -> `escape["trapped_tir_above_tissue"]` (NaN direction) or `["lost_at_coverslip_rim"]`. OFA = front
  surface of `objective_front_element`. `phantom_objective_rays` (per depth; only rays at the OBA kept, with counts)
  and `_stage_a` runs are kept in the module's own `_kept` (`_KeptByBytes`, LRU within `KEPT_BYTES` = 1 GB, ~30 MB a
  depth at 5e5 photons), not `collection._kept_result`. `objective_trace`: one run, every photon (uncached, for
  inspection). Downstream `collection._behind_objective` unchanged on a copy with elements renamed by index
  (`_numbered`); `lost_at` -> cumulative `PlaceArrival`s (OFA, OBA, "<name> (element i)" behind, `IMAGE_PLANE`,
  `DETECTOR`), of emitted and of OBA, SE from replicates. Geometric only (no glass/coating/Fresnel in Stage B). Traced
  at `phantom.wavelength_nm`.
- `c.scattered_rays_at` (WP3, 2p_tissue_phantom #19; tool `get_scattered_rays_at`, `Bench.scattered_rays_at`):
  `scattered_rays_at(state, phantom, emitter, depth_um, *, z_mm | element, aperture_diameters_mm, photons, replicates,
  seed, oba_radius_mm_override, angle_edges_deg, radius_edges_mm)` -> `RaysAtPlane` (Fig. 5b). Takes the rays at the OBA that
  `c.scattered_collection.phantom_objective_rays` keeps (same `_kept`: a sweep of planes or apertures at one depth costs
  no new Monte Carlo), carries them straight (nothing between the OBA and the plane is traced; a note names it) to a
  plane (a bench z, or the front of an element by index or name; in front of the OBA -> `ValueError`). Gives per
  diameter `ApertureFraction` (share of the rays at the OBA inside the centred circle, SE across replicates, and the
  paper's `theta_f_deg` from `aperture_theta_f_deg`: tan = (D/2 - r_OBA)/distance, 2.89 and 10.14 deg for Ø23 and Ø38 at
  58.45 mm with r_OBA 8.55 mm), and `Histogram`s of the angle to the axis and of the radius at the plane (shares of the
  rays at the OBA), on fixed bins (angle 0-90 deg in 1 deg steps; radius 0 to the larger of the largest aperture's and the
  OBA's radius; `angle_edges_deg` / `radius_edges_mm` override) so depths overlay; a replicate with no rays -> NaN and a
  note. r_OBA = `oba_radius_mm` (clear radius of the objective's last surface: an aperture's own; a lens's is not its
  pupil's, noted, give the override; an open back aperture has none -> theta_f NaN and a note). The OBA is at the
  objective's `back_z` here and in `c.scattered_collection` (`PlaceArrival`). `element=` plane = the element's `z`. Pure helpers `plane_positions`, `plane_statistics` take any rays.
- `c.phantom_footprint` (window's footprint diagram and Detector tab with a phantom): `phantom_on_surface(state, phantom,
  emitter, FootprintSurface, photons, replicates, seed)` -> `PhantomOnSurface` (every photon reaching one surface of
  `footprint_surfaces`, pooled replicates; `inside` its clear aperture; on the image plane `delivered` = detector/opening/NA as
  `c.collection`; `fraction_arriving` / `_inside` / `_delivered` of emitted). Behind the objective: the kept OBA rays traced
  on; in or in front of it: Stage A (kept) launched (`scattered_collection._launched`) and traced from the SP; open
  aperture: carried straight. Shares equal `PlaceArrival`'s (test). `density_image` (2D histogram, shares of emitted,
  `density_bins` ~ sqrt(n)/2 in 21-81), `view_half_width_mm` (99th-percentile reach, capped at 2 aperture radii),
  `design_phantom_on_surface`. GUI `g.phantom_density`.
- `c.scattered_paths` (demo 261209; no OM wrapper: only `g.scattered_light` uses it, on a copy of the OS in a thread):
  `compute_scattered_paths(state, phantom, emitter, fraction=0.9, sample_rays=100)` -> `ScatteredPaths`: the default
  sampling's Stage A runs (`_stage_a`, shared with `phantom_objective_rays`), launched (`_launched`) and traced through
  the whole design surface by surface keeping positions. Envelope `z_mm`/`radius_mm`/`going`: radius holding `fraction`
  of the photons going, up to the OBA only the collected ones; `STEPS_PER_GAP` points a gap (straight lines, z = median).
  `ray_z_mm`/`ray_y_mm` (surfaces x rays, NaN after a stop); `AngleHistogram`s `leaving_tissue` (in the tissue, 1 deg)
  and `leaving_objective` (after the objective's last surface, 0.25 deg; 4 bins = `scattered_rays_at`'s 1 deg, Fig. 5b);
  `acceptance_deg` (axis fan from the tissue top, 0.1 deg steps). Fold mirrors -> `unavailable_reason`.
- `c.dispersion`: `compute_dispersion` -> `DispersionResult` (`pulse_duration_fs`),
  `compute_dispersion_spectrum`, `group_velocity_dispersion`, `broadened_pulse_fs` (#87). A black
  box adds `Surrogate.group_delay_dispersion_fs2` (`c.black_box`; `DispersionResult.black_boxes`,
  also among `lenses`): lambda^3/(2 pi c^2) d2P/dlambda^2 of the surrogate's path `E` of the central
  ray, exact second derivative of the interpolating sum of powers; only inside the file's
  wavelengths, so the default spectrum is cut to them (`DispersionSpectrum.notes` says the range).
  Each of the two refuses on its own reason (window: `g.glass_readout`, `g.glass_dialog`; report:
  `r.glass_report`; `get_dispersion["black_boxes"]`).

- `c.vignetting`: `compute_vignetting` -> `VignettingResult` (#50): the selected fld swept from 0;
  share transmitted (also cut by the image surface's clear opening, `image_surface.
  inside_image_aperture`, named "the image surface's aperture"; #225) and `Blocker`s (the element
  that stops each lost ray), and relative
  illumination with the aperture filled (`stop.with_stop_filled`; with the scan mirror on, the
  mirror's face as seen at each angle is the aperture, `stop_name` "scan mirror", #134): light through per patch of
  scene over the image area the chief ray maps it to (`covered_area`: polynomial fit over the
  pupil). NaN for a collimated output with no image (`wavefront.output_is_collimated`) and diverging
  beams. With the EP in front of the stop the stop is in `stop.stop_holder(state)` (the whole
  design), not in the cut-off one: `stop_name`, `stop_chosen` read it there (#263). Plot data: `plot_geometry`
  (`vignetting_curves`, `vignetting_text`, `vignetting_notes`); GUI `g.sweep_panels`.

- `c.wavefront`: `trace_wavefronts` -> `PupilWave`: each ray's phase about the exit pupil's
  reference sphere centred on the chief ray's point on the IP, as Zemax's OPD (start path + OL's
  `opd` + `_to_reference_sphere_mm`, whose radius is `c.overlays.exit_pupil_distance_mm` over the
  chief ray's N; infinite = plane-wave extrapolation; start and end paths times the SP and
  IP media's n, #188; `cosine_l/m` are the rays' own, optical, n' times them); wavefront error (piston and tilt
  removed by `PupilWave.without_tilt`, every ray counted by its amplitude, #244: a plane in the rays' cosines `cosine_l/m` where there is an image, in the
  normalised pupil coordinates `pupil_x/y` for a collimated output (`tilt_in_pupil`), #243 #219), PSF (Debye sum, `intensity`, over the waves `psf_cosines`: each ray's wavelet from its
  point on the reference sphere to P, `_directions_from_sphere`, not the ray's own `cosine_l/m`,
  which RMS, tilt and MTF keep, #198), `strehl` (peak search). `compute_psf` -> `PsfResult`
  (#49), `compute_wavefront_vs_field` -> `WavefrontVsFieldResult` (#47). Collimated output:
  `PupilWave.against_plane_wave` (`collimated` in the result; no PSF; phases on a plane across the
  chief ray, `_on_plane_across_chief_ray`, #219). IP far from any focus and
  not collimated (#218): the wavefront and RMS are given as Zemax's (defocus included); PSF and
  Strehl only where `is_resolved`, else `PsfResult.unavailable_reason` = `OUT_OF_FOCUS_PSF_REASON`
  (with `rms_wavefront_waves` set) and a NaN Strehl in the sweep. Grids: `pupil_grid`,
  refined to `FINE_PUPIL_SAMPLES` where too steep, and no PSF or Strehl if still too steep.
  Where the first grid over the whole pupil has blocked rays (`PupilWave.some_rays_cut`),
  `c.pupil_fit.find_light_box` finds the light and the same number of rays are laid over its box
  (`_box_grid`; `fraction_through` from the area they stand for). `PupilWave` also keeps each
  ray's `pupil_x/y` and `image_mm`; `trace_pupil_points` traces chosen pupil points (fans);
  `trace_wavefronts(edge_rays=True)` / `with_edge_rays` (#261): for a cut field whose wavefront is
  `is_smooth_between_rays`, rays on the edge of the light (`PupilWave.rim`, found by `c.pupil_fit.edge_locator`)
  and the triangles of the lit part (`c.rim_quadrature`) so that `PupilWave.nodes`, which `rms_waves`
  and the map's RMS and P-V integrate over, has the edge in its place; off by default, on for
  `compute_psf` and `compute_wavefront_map`; PSF, MTF and every other consumer use the grid;
  `no_image_reason`, `widest_without_aliasing_mm`, `psf_centre_mm` are shared with
  `c.encircled_energy`. RMS of an UNCUT pupil (#271): `with_quadrature` (also `trace_wavefronts(quadrature=True)`;
  `compute_psf`, the sweep, `compute_wavefront_map` call it) traces the field again at the polar Gauss-Legendre
  points of `c.pupil_quadrature` (12 rings in r^2 x 36 spokes = 432 rays, one trace for all the sweep's fields, the
  grid's reference via `ChiefRay`) and `PupilWave.nodes` integrates over them (`quadrature`, `quadrature_share`);
  not for a cut pupil (edge rays instead) or one with jumps from ray to ray (`has_no_jumps`: largest grid step over 4 RMS; 2.7 at worst on smooth wavefronts, 5 to 13 on twinkle_collection and 4f_scan_system). Strehl, PSF, MTF stay on the grid. GUI `g.wavefront_panels`; report `r.wavefront_figures`.

- Report only for now (#229, Rob's choice), no panel, no OM wrapper (`r.aberration_report`
  calls them on the OS; `PLOT_KINDS` gives them to scripts and agents):
  - `c.seidel`: `compute_seidel` -> `SeidelResult` (per lens surface S1-S5, CL, CT in mm,
    Welford/Zemax signs; `sums`, `wavefront_coefficients_waves` W040 = S1/8 ..., `waves_by_surface`, `to_dict()` for agents (#323); `lens_notes` + `scale_note` (and `lens_brief_notes` + `brief_scale_note`, a few words for the GUI panel): one line when a paraxial lens with aberrations is read scaled (beam fills < 98 % of it or largest field != its full field: W040 x rho^4, W131 x rho^3 H, ...); its H = `aberrated_lens.paraxial_field_slope` / tan(full field), as the trace; `field_angle_at_element_deg` for `c.aberrated_lens_fit`; no note for a lens with every term 0). `Bench.seidel` / `get_seidel` (scripting.md). From OL's
    `optic.aberrations.third_order()` on `build_optic_for_beam` or `build_optic_for_object` with the largest
    fld as full field and every fld wavelength added; OL's sums are minus Welford's, so turned
    round (`test_seidel`: S4 = H^2 c dn/(n n'), CL = h^2 phi/V, W040 = -rim OPD at paraxial
    focus). OL's marginal ray is positive at the stop, Welford's at the entrance pupil: through a
    stop that images the pupil inverted (behind an intermediate image) S2, S5 and CT
    (`ODD_IN_MARGINAL_RAY`) are turned round (`_marginal_ray_starts_below_axis`; Zemax's sums on
    evaluation_plane_stop_behind). An even asphere's r^4 term A4 is added by `_asphere_terms` (OL's third-order conic
    term has only K): 8 A4 dn h^p hbar^q to S1, S2, S3, S5 (p,q = 4,0; 3,1; 2,2; 1,3), so the stop
    shift is built in and a flat aspheric face works (#237; `test_seidel` against Zemax's
    per-surface table on AL2550G, both ways round). r^6 and up are beyond third order; the r^2
    term is not seen by OL's paraxial rays (the evaluation repo's upstream/repro_paraxial_ignores_asphere_r2.py). Stop: filled stop else first lens front (beam offsets, pivots ignored). Given a design
    cut at the EP (#249) the rows and sums are those of the surfaces in front of it, the rays, stop
    and pupil the whole design's (`SeidelResult.evaluation_plane`, `surfaces_in_front`). Refused:
    any ideal lens or black box in front of the EP, or anywhere with no EP (OL gives an ideal lens no terms; a box has no surfaces; one behind the EP is allowed, #276), afocal output. A paraxial lens with aberrations is not refused (#323): `_put_aberrated_lens_terms` makes its row its dialled terms through the paraxial rays (`c.aberrated_lens.seidel_terms_mm`, optics.md), no colour; its thin lens adds nothing (OL's would give it a stray S5). Rows: lens surfaces only (mirrors and
    apertures add nothing, so fold-mirror invariance holds).
  - `c.wavefront_map`: `compute_wavefront_map` (selected fld, 65-grid of `trace_wavefronts`,
    OPD from the chief ray, nothing removed, as Zemax; P-V, RMS, RMS without tilt) and
    `compute_opd_fan` (each fld wavelength, 101-ray y and x fans via
    `wavefront.trace_pupil_points`). Collimated output: against a plane wave.
  - `c.encircled_energy`: `compute_encircled_energy`: diffraction (PSF on a square grid,
    ring-averaged, integrated 2 pi r I dr, over the whole PSF by Parseval, `PupilWave.psf_total_over_peak_mm2`),
    geometric (same rays' landing points, `PupilWave.image_mm`), perfect lens 1 - J0^2 - J1^2.
    Within 0.006 of the perfect lens: the grid's stepped rim adds light to the rings.
  - `c.telecentricity`: `compute_incident_angles` -> `IncidentAngleResult`: selected fld swung
    0 to max (`swung_to_angle`), chief and pupil y = +-1 rays, angle to the image surface's
    normal in the meridional plane, against chief ray image height.
- `c.beam_crossing`: `compute_beam_crossing` -> `BeamCrossingResult` (#57): for beams at two or
  more angles leaving collimated, the selected fld swung from 0, each beam centre as a line behind
  the lenses: crossing z against angle, movement on any plane, plane of least movement, and for
  two lenses or asms how far the planes are from a 4f relay's focal points (`PlaneOffset`).
  Report only (`r.crossing_report`); no panel or script access yet.
- `c.tolerancing` (#252): one build and its criterion. `field_grid` -> `FieldGrid` (13 points:
  axis, +-x/+-y at half and full field, 4 diagonals at full, from the largest fld; criterion
  wavelengths); `tolerancing_unavailable_reason`; `evaluate_build(OS, grid, errors, gaps)` ->
  `BuildResult` (judged at the EP when it is separate, #253; `image_z_mm` and `refocus_mm` are of
  that plane; `_plane_moved` keeps the EP in its gap): the shimmed gaps set first (`_set_gap`: parabolic search of the fields' mean
  wavefront variance at their common focus, within +-`GAP_SEARCH_SPAN_MM` and
  `MIN_COMPENSATOR_GAP_MM` above touching), then the IP refocused on the build's own focus
  (`_best_common_focus`: minimax of the Marechal estimate over the fields, from each wave's
  exact variance parabola in defocus), then the PSF-peak Strehl ratio of each field
  (`STREHL_PUPIL_SAMPLES`, refined at `FINE_PUPIL_SAMPLES` where steep) and the focal surface
  (tilt, P-V, flatness), axis image shift and angle, field scale, and `refocus_mm` (focus
  travel: from where `perturbed` put the IP, which gap/thickness errors and the shim move with the
  rear; the EP goes with the lens behind it). The refocus steps go on until one is under
  `REFOCUS_TOLERANCE_MM` (cap `REFOCUS_MOST_STEPS`, then `BuildResult.refocus_converged` False, and a
  note and `MonteCarloResult.unconverged_builds`, #281). Grid points off the y axis are beams leaning their way, swung by `swung_to_angle` to the
  whole angle (pivot and vignetting as in y). Source errors move the grid's light per build
  (`moved_light`).
- `c.tolerance_analyses` (#252): `run_tolerance_analysis(OS, progress, monte_carlo)` ->
  `ToleranceResult` (`to_dict` for Bench/MCP): sensitivity refocus-only and compensated
  (`SensitivityRow`, x/y twins of a round design computed once, `is_round`), auto-pick of a
  gap to shim (`AUTO_PICK_GAIN`), holder spec / inverse sensitivity (`HolderLimit`: the size
  at which the worst Strehl drops by `strehl_drop`, log-log bracket search to
  `MOST_LIMIT_FACTOR` x tolerance), seeded Monte Carlo (`MonteCarloResult`, uniform in each
  +-tolerance, with a refocus-only twin when gaps are shimmed). `error_terms` (the source's
  first, element index `SOURCE_INDEX` = -1: name it with `ToleranceResult.name_of`, never
  `element_names[i]`);
  `evaluate_errors` = what-if of one set of errors against the design. With a separate EP:
  `ToleranceResult.evaluation_z_mm` (in `to_dict` only then), `EVALUATION_PLANE_NOTE` in `notes`,
  and the report, GUI tooltip and summary name the EP as the refocused plane.
- `c.tolerance_advice` (#252): `advise(ToleranceResult)` -> `ToleranceAdvice`, the verdict:
  quality of a build (Monte Carlo p10/p50, else estimated from the sensitivities), each
  error's `HolderAdvice` status (`MUST` limit < tolerance, `CARE` within `CARE_FACTOR`,
  `RELAXED`), `ShimAdvice` (gap change covering 90/95 % of builds), focal tilt and edge
  defocus, image shift, refocus travel. `result_and_advice` = every number for Bench/MCP.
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
- Image in a medium (#188): `SpotResult.numerical_aperture` is n' sin(theta') (`image_index`,
  from `c.media.image_index`), so Airy radius 0.61 lambda / NA; `depth_of_focus_mm` n' lambda /
  NA^2. EFL (`system_summary`) and f-number use 1/power: OL's `f2` / n'.

- `c.polychromatic`: one fld at every wavelength of the design, equal power each (#89):
  `compute_polychromatic_spot` -> `PolychromaticSpotResult` (rays about their common centroid,
  lateral colour), `compute_focal_shift` -> `FocalShiftResult` (`real_focus_mm` of
  `c.focal_rays` along the wavelengths), `compute_polychromatic_mtf` ->
  `PolychromaticMtfResult`: `c.mtf.mtf_of_waves` over all wavelengths, phases at one point, so
  lateral colour counts; with one wavelength it is `compute_mtf` (agrees with OL's `FFTMTF` to
  0.01 on axis, `test_mtf`). GUI
  `g.polychromatic_panel`; report `r.polychromatic_figures`.

- `c.image_simulation` (#125): a picture as the design images it, geometric, on demand.
  `prepare_image_simulation` -> `ImagePlan` traces one radius of a flat scene (tangents of
  angles for beams, mm for an object) at each colour (`default_wavelengths_nm`: C, d, F, or the
  design's), lit as the selected fld (centred, no vergence, beams pivoting at the stop or first
  surface; the limiting aperture filled if the fld overfills it); `render_image` (arrays only, so it can run in
  a thread; progress and stop) interpolates and rotates each ray's landing point and adds up
  light (linear; pictures are sRGB: `to_light`, `to_srgb`). Pupil places stay fixed as the cell
  turns round the axis (each radius is traced from a polar pupil grid, `_pupil_grid`): turning
  them with it drew rings far from focus. Shading: ray blocking, plus
  `c.vignetting.light_from_scene` for a filled aperture. `chessboard`, `load_picture` (EXIF
  orientation; large pictures shrunk). GUI
  `g.image_simulation_window`; plot `r.image_figures`. Not in the report (too slow to keep live).
  Follows the EP (#249): `prepare_image_simulation` cuts the design (`evaluated_state`); a copy of a
  cut design must be made with `_replaced` (changes `whole_design` too, which aims the light);
  `ImageSimulationResult.evaluation_plane` is the caption.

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
- A clip is not rotationally symmetric. `c.image_simulation` (one traced radius, rotated) refuses
  where a mirror clips any of the light, found with 16 directions round the axis, mirrors in and
  out (`_mirror_clipping_reason`). The transmitted beam (`analysis._probe_transmitted_beam`: f-number) is found from
  fans in 36 directions where a mirror clips (the f-number from the circle of the same area); a
  bench with none keeps the one fan. The MTF has the true pupil, so tangential and sagittal swap
  with the turn (and a pivot at a mirror, #169, or the scan mirror, #134, count).

- `c.focal_links` looks through mirrors (`_past_mirrors`): a gap label is on the gap in front of
  the plane. `c.key_planes.foci` skips mirrors.
- Orientation: with an odd number of mirrors the real image is mirrored; results stay in unfolded
  axes and say so with `c.fold_path.image_orientation_text` (nothing for an even number): figures
  (`draw_named_plot` footnote, `ORIENTED_PLOTS`), report subtitles (`with_orientation`),
  `image_orientation` key of the tools, `ImageSimulationResult.image_orientation`, tab tooltips.
- Transmission and dispersion notes say mirrors are perfect and add no GDD.

## Selected fld vs all flds
Spot, SV and detector: every fld. Through-focus, MTF, ray fan, field curvature, f-number,
autofocus: the selected fld (`OS.selected_field`). Footprint (the "Field of view" tab) and RMS
against angle: the selected fld is swept; the footprint shows every fld too. The footprint
diagram: every fld, no sweep.

## Beam profile (#133)
Every ray average or share takes `c.beam_profile.ray_weights`; a spot's rays take
`SpotPupil.weights` (that times the area each ray stands for, `c.spot_pupil`); `c.field_sweep`'s
back aperture result also carries `mirror_share` (power off the scan mirror against angle),
drawn with `plot_geometry.power_curves`. The Airy radius stays the uniform-pupil one; with
Gaussian beams everything that shows it says so (`beam_profile.airy_note` / `airy_name`, a
result's `airy_note`, `figures.note_airy`, `analysis_panels.show_airy_note`).

## How to add an analysis
1. Result dataclass + `compute_x(state)` in `c.analysis` (or a new `c.<name>` if large, like
   `c.distortion`). Reuse `trace_fast` rays where possible; avoid extra traces.
2. Test against a known value (paraxial formula, Zemax number, or OL).
3. If it means nothing for some designs: a rule in `c.availability`, an `unavailable_reason`
   in the result, and its tab in `MW.update_tab_availability`.
4. OM wrapper (bench.md). GUI panel on the slow path (gui.md). Report figure + explanation
   (report3d.md). `DesignTools`/`Bench` access (scripting.md). The footprint diagram (#238) is
   the worked example: `c.footprint_diagram`, `OM.compute_footprint_diagram`,
   `g.footprint_diagram_panel` (tab in `MW.mtf_tabs`, drawn from `MW.update_mtf_tab`),
   `figures.PLOT_KINDS` + `r.footprint_figures` + a card and an `EXPLANATIONS` entry in
   `r.html_report`, `ct.sweep_tools.get_footprint_diagram`, `Bench.footprint_diagram`.

## Rules and pitfalls
- **A vignetted ray fan is not compared with Zemax's at its low end (#258).** Zemax draws a fan
  point only if its ray and the one before it (0.02 lower in the pupil) both get through, so its
  window loses its first open point; RayCrafter's `compute_ray_fan` window is the true one.
  Never move a rim or the aiming to close that gap: the same rays are stopped as in Zemax and the
  fan errors agree (`test_ray_fan_zemax_window`).
- **Tolerancing (#252)** takes minutes: never on the fast or slow path, only on request, in a
  worker (`r.tolerance_process`) or a background tool. It judges each build at the IP, or at a
  separate EP (`evaluated_state` of the build, #253: the EP is the plane refocused, the IP stays
  put, lenses behind the EP score 0 unless a stop behind it sets the pupil). A new kind of build error goes in `c.perturbation.ERROR_KINDS` (applied in
  `perturbed` or `misalign`), a tolerance for it in `c.tolerance_set.TOLERANCE_NAMES` and
  `ERRORS_OF_TOLERANCE`, its default in `c.tolerances.lens_tolerances`, its words in
  `c.tolerance_analyses.ERROR_WORDS` and the report's `TOLERANCE_WORDS` / `ERROR_OF_COLUMN`.
  The source (#254) is "element -1" in terms and errors: never index a list with a term's
  `element_index` (-1 is the last element); `ToleranceResult.name_of`.
- **The evaluation plane** (#245, bench.md `c.evaluation_plane`): spot, through-focus, focus rays,
  PSF, MTF, ray fan, field of view, RMS/field, field curvature, distortion, Strehl/field, colour,
  vignetting, availability, and the report's wavefront map, OPD fan, encircled energy and angle of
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
  cut field, so not in sweeps or Monte Carlo. Not applied where the wavefront jumps from ray to ray
  (`is_smooth_between_rays`: twinkle_collection), where a linear wavefront between rays is wrong.
- RMS wavefront over an uncut pupil is integrated at polar Gauss-Legendre points, never summed over the PSF's
  grid (#271): the grid's RMS was 1.0 to 1.5 % short at 33 across, 0.15 % at 129, 0.02 % at 513 (the rim's staircase and
  trapezoid error, 1/N^2), where 12 x 36 points agree with 48 x 160 to 1e-5 (1e-8 on the default bench) and with Zemax's operand. A new consumer of the
  RMS gets it through `PupilWave.nodes` / `rms_waves` after `with_quadrature` (on a collimated output, after
  `against_plane_wave`, which carries the quadrature along). It adds 1 to 10 % to the sweep (100mm_TL_asphere, 11 angles: 0.744 -> 0.751 s; `test_the_gui_path_stays_within_its_time_budget` asserts the one extra trace of 432 rays and prints the times). Every wavefront best focus uses the same nodes (#275): `PupilWave.focus_parabola` (variance against the plane's shift, from `nodes`) is the one place; `best_focus_offset_mm`
  (wavefront autofocus, `c.focusing`, traces with `quadrature=True`) and `c.tolerancing`'s refocus, `rms_waves` and focal surface all call it, so a cut or jumpy pupil keeps the grid there too. Not in the tolerancing's gap search (`SEARCH_PUPIL_SAMPLES`, 1 to 2 % is enough to find a minimum) and the Strehl ratio stays on the grid. Cost: wavefront autofocus 5 to 23 ms -> 8 to 35 ms; a tolerancing build 10 to 15 % more (see the log).
- `c.wavefront` uses its own rays, so offsets, a filled stop and vignetting count (OL's wavefront
  ignores them, #10). Only the `opd` is OL's, corrected for paraxial lenses
  (`c.ideal_lens_path`). Checked against OL on axis, theory, and SMOD4.5 against Zemax.
- Phases are about the exit-pupil reference sphere, as Zemax's OPD (#199; #219 had found it for
  the RMS wavefront number): per ray 1e-7 waves against Zemax's rays_at_image.csv `opd` (minus
  the path) on the fold designs, 1e-5 on an object under a coverslip (virtual pupil). The plane-wave
  phase (infinite radius) is wrong by s^2 / 2 R for a ray s from the chief ray: 0.1 wave and an
  MTF off by 0.1 for a 50 um spot with R = 39 mm. The pupil is the paraxial one, found from the
  chief ray as launched (`exit_pupil_distance_mm`; for a beam, with its offset removed in y and x:
  a galvo's `offset_x_mm` once gave 0.9 mm for the scan lens's -753 mm, #210). Do not
  use `compute_annotations`' exit pupil for it: where no stop is chosen that aims the chief ray
  at the first lens's centre, not along the beam as launched (fold_SMOD45: 0.16 mm against Zemax's
  76.35, which is the beam's own chief ray; the exported ZMX has its stop at the beam's pivot).
  The direction cosines stay the rays' own: pairing the sphere phase with the cosines of where each
  ray meets the sphere made the MTF worse (0.095 against 0.012 at 2 deg, fold_one_up).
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
  is defined wherever the IP is. Refuse the PSF only for a collimated output or a wavefront the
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
  so MTF = |FT(PSF)| (`test_pupil_density`). It matters only where J varies: an ideal (tangent
  law) lens at NA 0.64 (J over 2.8x), not a sine-condition lens or low NA. Do not give the rays
  equal amplitude again (that is 1 / J in (l, m), Zemax's Huygens) nor the pupil an even
  brightness (Zemax's FFT MTF): neither conserves energy. Neither Zemax MTF is then a reference
  for such a lens. `OBLIQUITY_EXPONENT` (0) is the open choice between that and the scalar Debye
  integral's extra N^-1/2 (see the log).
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
### 261123 Modelling choices in the analyses (pilot)
D: through-focus and autofocus propagate traced image-plane rays in straight lines (no re-trace).
Field curvature = least-squares focus of ray fans, not OL's `FieldCurvature` (superseded 261203). Beam vergence =
object at -1000/V mm. Airy radius uses NA from the traced rays.
W: each fast (<1 ms vectorised) and right for any vergence or tilt.
N: the vergence rule was superseded by 261124 "rays launched by RaCr" (optics.md).

### 261124 f-number from the transmitted beam
D: f/# = |EFL| / diameter of the on-axis beam that gets through every lens, shown e.g. "f/1.9
(beam clipped to 10.8 mm)" when a rim cuts the beam.
W: an overfilled lens's rim sets the cone. Probably differs from Zemax paraxial F/# (system
aperture, #5); matching Zemax not the aim. No field stops yet. Cost: see gui.md "Responsiveness
first" (computed only when not dragging).
N: 261204 (#5) Rob kept it. Users are told in the `SystemSummary.f_number` docstring (links evaluation's clipped_negative_lens). Equals
Zemax image-space F/# when unclipped; where clipped Zemax ignores apertures (Float By Stop Size: stop).

### 261126 Distortion measured against the near-axis magnification (#30)
D: ideal grid scaled by the image/object ratio of a near-axis point on the IP, not paraxial M.
Corners at the farthest object point. Traced by RaCr (`c.distortion`).
W: with paraxial M a defocused image reads as distorted; Zemax and OL avoid it the same way.

### 261129 Field sweeps: footprint and RMS against field angle (#45, #46, #78)
D: the selected fld is swung in y, pivoting where it crosses SP, or at the filled stop. RMS is about
each spot's own centroid, provisionally: Rob has no firm view yet. No GUI panel at this stage.
W: agrees with the spot diagram and the #99 table. OL's reference (primary wavelength's chief ray)
adds coma shift and lateral colour.

### 261129 2D scans in the analyses only (#108)
D: the footprint scans the chief ray over x and y angles with copies of the selected beam tilted in x (then
`replace(beam, angle_x_deg=)`), never stored in a design. Rob's choice. (Superseded in part by #210:
a field may now tilt in x; see optics.md.)
W: gives the 2D field of view without touching state, files, field editor or ZMX.

### 261129 Rays through focus are a bottom tab (#82)
D: "Focus rays" tab beside spot and through-focus, slow path, zoomable. Rob chose a tab over
turning the side view into the close-up, or a separate window.

### 261129 Teaching overlays: one list, drawn by app and report (#85)
D: `c.overlays` computes them; SV (`g.teaching_overlays`, View menu, four groups) and report
(a Tutorial card in the report until 261206) draw the same list. With no stop chosen the front
of the first lens stands in, and says so (Rob's choice). Pupils from near-axis rays through the
stop, not OL's EPL/XPL, which need OL's own aperture set up.
W: as in the issue. Cost when on: ~2x the fast trace (17 vs 8 ms, 6 lenses, M-series), paid
on every change so they follow a drag; nothing when off.

### 261129 Coated surfaces reflect the vendor's published limit (#88)
D: within a coating's range, a flat reflectance per surface (A, B, C 0.5%; AB, D 1%; E, E1
1.25%; V coats 0.25% within 5 nm); outside it, and for lenses not in the catalogue, bare
Fresnel. Normal incidence, along the selected fld's chief ray. Said wherever shown. Rob's
choice of rule; the V-coat band width is ours.
W: the catalogue has no reflectance curves. One value for all, or ignoring coatings, rejected.
Known effect: a step at each range edge (e.g. A coats read 72% just past 700 nm).

### 261129 GDD counts the bench's glass only (#87)
D: no extra parts (objective, AOM) and no new design setting; the input pulse duration is typed
in the window's dialog and in scripts, not saved. Footer shows one transmission and one GDD
number; per-surface detail is in the web report. Rob's choices.

### 261129 Relative illumination from conservation of energy (#50)
D: irradiance = light a patch of the scene sends through (area of the transmitted beam across
its direction, or an object point's projected solid angle) over the image-plane area the patch
maps to (chief rays turned a little in x and y), relative to the axis, aperture filled (chosen
stop, else first lens). None for a collimated output or a diverging beam. Rob agreed.
W: dropped: the solid angle of one fld's rays at the IP (Rimmer), right only where the plane is
in focus; ACT508-200-A rose to 104% at 20 deg, energy gives 76%. Both give cos^4 for a thin lens.
N: Rob: these analyses are to be checked against Zemax (not yet done).

### 261129 Wavefront, PSF and Strehl from RaCr's own rays (#47, #49)
D: phases at the chief ray's point on the IP from RaCr's launched rays and OL's `opd`; PSF by
the Debye sum over the rays (uniform amplitude); Strehl its peak; RMS with piston and tilt
removed, on the current IP. None where the IP is far from a focus or the output collimated.
Rob agreed. OL's wavefront and FFT PSF rejected: they ignore offsets (#10) and a filled stop.
W: checked: first dark ring at 0.61 wl/NA, defocus RMS, Marechal, OL on axis (within 7% in
RMS). SMOD4.5 against Zemax: on axis RMS 0.013/0.033/0.100 waves vs 0.009/0.027/0.072 (850,
940, 1100 nm); off axis wrong from OL's ideal lens (#1248), which results say.

### 261129 Ideal lenses' optical path corrected in RaCr's wavefront (OL #1248, #47)
D: `c.ideal_lens_path`: at each paraxial lens add W(a, V - 1/f) - W(a, V) in place of OL's
path, W the exact path of a spherical or plane wave, (a, V) fitted per fld to the arriving
slopes. Applied to the traced rays, OL unpatched. MTF (OL's own) stays wrong. Rob agreed.
W: exact for any stigmatic light, on or off axis, so no case to detect (a first idea, right only
for parallel light going in, was dropped). Not a monkeypatch: the evaluation repo already
replaces OL's thin-lens method (ray direction after a mirror), which would clash.
N: SMOD4.5 vs Zemax, RMS waves at 0 / 10 deg: 850 nm 0.012/0.158 vs 0.009/0.181; 940
0.028/0.123 vs 0.027/0.145; 1100 0.072/0.063 vs 0.072/0.087 (Zemax digitised, ~0.01).

### 261129 Polychromatic MTF from RaCr's wavefronts (#89)
D: the equal-power mean over wavelengths of each complex OTF, the pupil's autocorrelation from
`c.wavefront`'s rays resampled on direction cosines, all phases at one image point. Rob agreed.
W: lateral colour counts. OL's `FFTMTF` rejected: magnitudes only, and wrong for ideal lenses off
axis. Transforming a computed PSF rejected: cutting it off biases the low frequencies.

### 261129 Image simulation: geometric, from one traced radius (#125)
D: one radius of a flat scene traced per colour and rotated, light added up picture to image;
shading from a filled aperture, as relative illumination, plus what blocks the fld's own rays;
white = C, d, F unless the design is not visible; pupil places do not turn with the radius. Rob agreed.
W: fast, and enough for a symmetric design. Rejected: shading from the fld's own cone (a fixed NA
does not dim as cos^4); places turning (rings far from focus) or random per cell (grain).

### 261130 Analyses that mean nothing are greyed with a reason; Strehl when collimated (#114)
D: through-focus needs a real focus (autofocus's test), field curvature that and a fld off axis,
PSF an image on the IP; else empty, with a reason, in every front end. A collimated output keeps
RMS wavefront and Strehl. Rob agreed.
W: a "best focus" there was arbitrary. Rejected: gating on "collimated" (a later lens may focus).

### 261130 Collimated Strehl is against a plane wave (#114)
D: each ray is carried to a plane across the beam on the IP and compared with a flat wavefront,
tilt removed, i.e. focused by a perfect lens there (`PupilWave.against_plane_wave`). Rob agreed.
W: parallel rays referred to a point on the IP, as for an image, mean nothing. Strehl and RMS do
not depend on that lens's focal length. Checked against theory; not yet against Zemax.

### 261130 MTF: shrink the pupil to what gets through; catch two errors only (#14)
D: keep the shrunk pupil; catch only OL's two untraceable-ray `ValueError`s, by message,
around `FFTMTF`. Both are OL workarounds (`optiland_fix.md`).
W: unshrunk, the cutoff is the whole pupil's (170 against 66 cycles/mm behind an iris). The
bare catch could hide RaCr's own errors.

### 261201 Nearly afocal: |EFL| over 10 times the longest lens focal length (#130)
D: with a beam collimated in and out; then EFL and BFL infinite, no f-number, as if exactly
afocal, in the summary and reports. Rob agreed.
W: collimated output alone hid a weak lens's EFL (the report did). A fixed limit (10 m) rejected:
a 300 + 30 mm telescope 1 mm off has 9 m, and a 20 m lens is no telescope.

### 261201 Afocal output: distortion measured on the leaving rays (#124)
D: if `availability.has_afocal_output` (#130's nearly-afocal test), `c.distortion` compares the
slopes (f-tan) or angles (f-theta) of the rays that leave, scaled by the angular magnification
measured next to the axis, instead of their positions on the image plane. Titles, axis labels,
the agent tool (`angular_magnification`, `measured_on_output_angles`) and the explanation say
so. Rob agreed; the same test will decide the afocal flag of the ZMX export.
W: Zemax gave 557.5 % for the 4f scan system in focal image space, the same meaningless number,
and -0.2416 % in afocal image space, which this reproduces. The divergence test of
`c.collimation` alone was rejected: a narrow beam through a weak lens is collimated too, and
that lens has a focal length and an image.

### 261201 No MTF for a collimated output; moved to `c.mtf` (#126)
D: none only if collimated with no image on the IP (`wavefront.output_is_collimated`); kept when
defocused, and for a weak lens at its focus. Rob agreed.
W: not the nearly-afocal rule (#130): a long-focus lens has an image. `c.availability` imports
`c.analysis`, so `compute_mtf` could not stay there.

### 261201 Hexapolar spot rays are weighted by the pupil area they stand for
D: `ring_weights`: exact averages of 1, r^2, r^4, r^6; all spots, foci, collimation, centroids.
Rob agreed to the fix. Positions and ray count unchanged.
W: equal weights overcount the rim (defocused RMS 8% too big, best focus of a lens with spherical
aberration 0.77, not 2/3, of the way to the marginal focus). Dense even sampling agrees. Rejected:
equal-area rings (no rim ray, so wrong NA), more rings (slower, error falls as 1/rings).
N: Optiland's hexapolar RMS counts rays alike, so differs.

### 261202 The Airy radius is the uniform-pupil one, and says so (#139)
D: with Gaussian beams the Airy radius is not recomputed; it is labelled "uniform pupil".
W: Rob's choice. To be revisited only if differences from Zemax become a problem.

### 261202 A lens face meets the medium beside it, not air (#186)
D: `c.glass_path` takes the gap's medium on each side of a lens; `c.transmission` counts a
face against a medium as bare glass against it (kind "in a medium"): a coating is for air.
Rob asked for the interface. The medium's own absorption and dispersion: #188.
W: the trace already had glass against water; only the transmission path assumed air.

### 261202 An image in a medium: NA n' sin, EFL and f-number from the power (#188)
D: spot NA = n' sin(theta'), Airy 0.61 lambda/NA, depth n' lambda/NA^2; EFL and f-number
use 1/power (OL's f2 / n'), so an ideal lens keeps f and f/# in water. Rob agreed.
W: follows "f is the power in air" (#186); OL's f2 is the image-side focal length n'/power.

### 261202 Water's absorption from Hale and Querry; its index from Daimon (#188)
D: transmission takes water's k from OL's H2O "Hale" (`m.absorption_source`), its index
and GDD from Daimon. Rob agreed.
W: Daimon's formula has no k; Hale's index has wrong dispersion. 30 cm passes 55% at 800 nm.

### 261202 The ideal-lens path correction allows for media; OL's MTF withheld (#188)
D: `c.ideal_lens_path` adds n2 W(n1 a/n2, (n1 V - 1/f)/n2) - n1 W(a, V); `mtf_reason` greys
out OL's MTF while an ideal lens has a medium beside it (#192). Rob agreed.
W: OL adds the air path in a medium (Strehl 0.086 into water). Upstream: evaluation#51.

### 261202 A heavily cut beam's spot is traced again where its light gets through (#129)
D: below 19 of 127 rays through, probe the pupil and fit the pattern to what passes; the spot's
weights add up to the share of light through. Under 3 rays: no focus and no collimation. Rob agreed.
W: one ray looked collimated. Rejected: refusing; fixing autofocus alone; more rings everywhere.
N: costs about 3 ms per cut field on each change (Mac). Gap optimisation: #193 (same fit per
trial gap; gaps compared by share of light, within 10%).

### 261203 Any cut of the spot pattern fits it to the light, not only a heavy one (#4)
D: `analysis.pattern_is_cut` / `fit_is_better`: a spot (and the collimation) with any drawn ray
stopped is traced again, fitted to the light (`c.pupil_fit`), and the fit is used if the opening is
round (>= 99% of the fitted pattern's drawn rays get through) or if fewer than 19 of 127 drawn rays
got through (as before). Gap optimisation keeps the 19 (it compares gaps by the share of light, #193).
Tried and rejected: fitting at every cut: a straight fold-mirror edge on a round beam (87 of 127
through) is a D, not an ellipse, and the fit left out its corners (RMS spot 7.5% off against 2%
for the plain pattern; fold_one_up and the other fold designs).
W: ACN127-020-A under a 20 mm beam passes the central 10.8 mm (37 of 127 drawn rays, 30% of the
light). Zemax's 8911 rays through reach 0.54 of the pupil's radius (the same edge: it does clip
at the back surface, as RayCrafter does, and the vignetted share agrees: 29.5% against 29.2 to 30.3%);
the drawn rings stopped at 0.50 and the Gauss-Legendre rings (r = 0.18, 0.41, 0.62) held only two inside
the edge, so the RMS spot, the radius of the light and the divergence came out 8% small (evaluation
clipped_negative_lens). Sampling, not a different clip.
N: costs the probe traces (about 3 ms, see #129) on every cut field, where it was only on heavy
cuts. `SpotResult.x.size` is no longer the number of pattern rays through: use `pattern_rays_through`.

### 261202 The MTF tab from RayCrafter's own rays (#174)
D: one wavelength of the colour MTF's method (`c.mtf`); OL's `FFTMTF` and its workarounds retired; per-axis diffraction limits of the pupil that gets through. Rob agreed.
W: OL's pupil model ignored offsets (#10), pivots in front of the first lens and mirrors (#169, #134) and cut cones (#142); ours agreed with Zemax to 0.003 (#169).

### 261202 Wavefronts sampled over the light that gets through (#174)
D: where a rim or aperture cuts the pupil, `c.wavefront` probes it (`c.pupil_fit`) and lays its grid over the light that passes. Rob agreed.
W: a grid over the whole pupil put the edge only to a grid step: cut-cone MTF cutoff 308 against 343 (Zemax 348) cycles/mm; now 346 at NA 0.04 and 0.3 alike.
N: costs a probe and a second trace only for a cut field (about 20-30 ms); uncut designs are unchanged to 1e-9. Edge placed to about 0.5% of the pupil radius, so cutoffs come out 0.5% low.

### 261203 A spot's numbers come from Gauss-Legendre rings; hexapolar rays only drawn (#170)
D: `c.spot_pupil`: spots trace hexapolar rays (drawn, weight 0) plus 6 Gauss rings in r^2 of
6i rays (the numbers). Non-drawing measures (foci, distortion, crossings) trace the rings alone;
collimation and gap optimisation keep the drawn ones for the rim. Rob chose hexapolar drawing.
W: area-weighted rings were up to 32% off (AL7560); Gauss within 0.01% of a 30x64 sum on every
evaluation design; no measurable fast-path cost. Rejected: Gauss rings drawn (no rim ray, uneven).
X: 261201 Hexapolar spot rays are weighted by the pupil area they stand for

### 261203 A finite object imaged at infinity: distortion on the leaving rays (#166)
D: an object point's output is afocal (`availability.images_at_infinity`) if collimated and its
on-axis image is over 10x the longest lens f from the last lens; distortion then compares output
slopes with object height (scale 1/f); EFL and f-number still quoted; ZMX export ticks Afocal
Image Space. Rob agreed. Zemax check: #203.
W: the image plane's distance set the scale (-30 or -40 for one objective). The #124/#130 rule
keeps one notion of "afocal". Checked by reversibility on AC254-050-A (1e-4 %).

### 261203 Afocal f-theta distortion follows Zemax: tan(leaving angle) against m * angle (#211)
For a collimated output Zemax's f-theta is tan(theta_out) / (m theta_in) - 1 (its "Real" and
"Ref. Cosine"); RaCr had theta_out / (m theta_in) - 1, 7.53 % against 4.82 % on
keplerian_telescope_no_eye. Decided (Rob) to report Zemax's number, with the plot title saying
"output tan θ vs m·θ" so the meaning stays clear. Focused images are unchanged. The f-theta grid
for an afocal output now holds slopes, so its axis labels are the f-tan ones.

### 261203 Field curvature is Zemax's: rays beside the chief ray (#215)
D: `compute_field_curvature` gives the tangential and sagittal focus of rays 1e-3 of the beam
radius either side of the chief ray (Coddington), along z from the chief ray's point on the IP;
blocked rays beside the chief ray still count, a blocked chief ray gives NaN. Rob decided on
Zemax's definition.
W: the best focus of a whole fan mixed in spherical aberration and coma (4-9 mm off Zemax on the
flipped aspheres and the biconvex singlet; 1.5-2.5 mm on the fold designs, where the cause was the
same, not the folds). Now within 0.005 mm of Zemax's plot.
X: 261123 Modelling choices in the analyses (pilot), its field curvature line
N: image in glass or water: shift in air, ~1/n of that in the medium (Zemax: -0.08434 mm on
paraxial_excitation_chamber, ours 0.1316/1.56). The real_lenses lesson's field curvature numbers changed (tangential 2.37 -> 1.81 mm at 10 deg).

### 261203 Ideal-lens path: the integral of the bent rays, not one fitted sphere (#217)
D: `c.ideal_lens_path` adds, at each paraxial lens, the line integral from the middle of the
rays' crossings of (n' L' - n L) . dr (L the direction cosines before and after, from n' tan' = n
tan - r/f), the arriving slopes a degree-4 polynomial fitted per fld (lower for few rays), 16-node
Gauss-Legendre along each line. Replaces W(a, V - 1/f) - W(a, V) of 261129 (a spherical wave fitted
to each fld); same for any stigmatic light, tested. No extra rays. Rob: match Zemax if not costly.
W: measured on Zemax's per-ray OPD (`PARM 2 1` is OPD mode 1, which "integrates the actual phase"),
rays at Zemax's pupil points, exit-pupil sphere as #219: rms difference 0.02 waves on a Galilean and
a Keplerian telescope with an ideal eye (RMS wavefront 5 and 9 waves) against 0.24-0.27 for the
fitted sphere, and 0.002-0.02 against 0.015-0.035 on SMOD4.5 at 6.5 and 10 deg. Tried and
rejected: integrating with each ray's own slope held fixed along the line (7 waves off), the sphere
of a parabasal ray (mode 0, 0.2-0.4 off). The path of the line (pupil line of true rays,
straight line in the lens plane) makes no difference.
W: Zemax's ray bending is Optiland's, n' tan' = n tan - r/f, in air and in media; leaving slopes
agree to 1e-15 on every ideal-lens evaluation design. The #217 Fail rows were not the lens: finite
objects fill the pupil differently (#220), and RMS wavefront uses a different reference (#219).
N: Strehl ratios move by up to 0.01 (SMOD4.5 10 deg 0.308 Zemax, 0.351 now, 0.361 before); RMS
wavefront against field by 0.15 waves of 5.6 on the telescopes (still wrong: #219).

### 261203 Phases about the exit pupil's reference sphere, as Zemax's OPD (#199, #219)
D: `c.wavefront` takes each ray to the sphere centred on the chief ray's image point through the
exit pupil (radius = pupil distance / N of the chief ray, negative for a virtual pupil), not to
the plane wave at that point. The PSF, Strehl ratio, RMS wavefront, MTF and the autofocus by
wavefront all use the one phase. Rob: match Zemax. (Decided here, not in #219 as planned, because
the MTF of the fold designs at 2 deg, 0.12 off, was this term.)
W: per ray it reproduces Zemax's OPD to 1e-7 waves (fold_one_up 2 deg), 1.6e-5 (object under a
coverslip, virtual pupil), 1e-4 (Galilean telescope with an eye, virtual pupil). The old phase
dropped s^2 / 2 R for a ray s from the chief ray. Fold designs at 2 deg: MTF difference 0.12 ->
0.012, RMS wavefront through the cut pupil 0.392 -> 0.353 (Zemax's map 0.347). The finite pupil
only matters where the spot is not tiny against R, so on-axis and fine images are unchanged.
X: the plane-wave phase at the image point of 261129 for the RMS number only.
N: Strehl against Zemax's Huygens PSF does not follow: fold_one_up 2 deg 0.096 -> 0.090 (Zemax
0.077), object under a coverslip 0.959 -> 0.954 (0.961), fold_clipping_mirror 0.190 -> 0.201
(0.157; #198). Left: fold_SMOD45/`SMOD4.5` (the last element is an ideal lens: per-ray OPD
differs from Zemax's by 0.019 waves RMS at 10 deg in smooth fourth-order terms) and the
asphere_Edmund67248 1 deg MTF (0.02: unchanged by the sphere or by finer sampling).

### 261203 The exit pupil of a galvo beam (merge of #199 and #210)
D: `exit_pupil_distance_mm` zeroes `offset_x_mm` as well as `offset_mm` before it launches the
chief ray just off the axis. W: the two branches were each green: #199 removed the beam's offset
(y only) and #210 then gave galvo beams an x offset (the mirror's pivot is off the axis), so the
"on-axis" chief ray still started off the axis, found a pupil at +0.9 mm instead of the scan
lens's -753 mm (virtual) and put the reference sphere about the wrong point. TWINKLE scan lens RMS wavefront (-8 deg) 0.096
against Zemax's 0.057 waves, excitation 0.0003 against 0.0045; both are Zemax's again. Test: the pupil is the same
with the beam offset or tilted sideways (`test_wavefront.py`).

### 261204 Ideal lens at high NA: what is left against Zemax's OPD is not a missing term (#217)
D: no code change. Per-ray check of `c.ideal_lens_path` against `rays_at_image.csv` `opd` (RayCrafter's
phase = -Zemax's opd; rays at Zemax's px, py; positions at the image agree to 1e-15, so they are the
same rays). SMOD4.5 per-ray rms difference (waves): 0 deg 2e-6, 5 deg 6e-4, 6.5 deg 0.0026, 7 deg 0.0038, 10 deg
0.0195. Tangential fan (px = 0) agrees to 1e-5 at every field; all the difference is sagittal, a smooth
-K x^2 r^2 quartic in the lens plane (K grows steeply with field), K ~ 7e-9 mm^-3 at 10 deg.
W: not the reference sphere (R from inf to 12.5 mm, either sign: 0.01947 either way), not the polynomial
(degree 3 to 6 identical), not the slopes' fit, not the path (straight, x-first, y-first, from vertex or
beam middle, or along the pupil line with real traced rays: 0.0180-0.0204; the real-ray pupil line is
mine to 2e-5). Optiland's OPD up to the lens is exactly Hamilton-consistent (gradient = L, M to 1e-12).
Zemax's own W is not consistent with Zemax's own rays at 10 deg (transverse aberration against
the gradient of W: slope -0.83 in x, -0.98 in y; ours -0.99, -1.00).
W: why no path is "right": the bent rays n' tan' = n tan - r/f are not normal to a wavefront once the
arriving light is aberrated. curl(n'L', n'M') = curl of the change in cosines, 1e-6 per mm rms on SMOD4.5 at 10 deg,
0.3 waves over the pupil; so the phase added by the lens depends on the path, and Zemax's path (mode 1 "integrates the
actual phase introduced by the surface for each ray traced") is not one of those tried. Zemax's per-ray
OPD cannot be a local formula: own-slope integral (each ray's own arriving direction) is 7.5 waves off
on the Galilean telescope; the integral with a locally linear arriving field is 0.017 off on axis where ours is 2e-6.
N: the floor, 0.02 waves rms, is the same on the telescopes (0.022, 0.024) and SMOD4.5 at 10 deg. fold_SMOD45 RMS
wavefront against field (0.0107 against 0.01) and SMOD4.5 RMS wavefront against field (-11.5 %) stay Partial/Fail.
Left: the path Zemax integrates along. Next step if wanted: an OpticStudio run of one ideal lens with an
aberrated plane wave in (e.g. a singlet with spherical aberration before it) and a sagittal-only fan.

### 261205 Ideal lens: the slopes are fitted to RaCr's own sampling, not the caller's rays (#233)
D: `c.ideal_lens_path.path_correction` no longer fits the slopes of the rays of the trace it corrects. `slope_fits`
traces `SAMPLING_RINGS` = 12 hexapolar rings (469 rays) of each field's whole pupil to the end of the system,
fits every ideal lens's arriving slopes with `fit_slopes` (rays stopped in front of the lens left out; those
the lens or later surfaces block kept, so the caller's rays lie inside the fit), and keeps the result per
(repr of the state + the whole design of an `EvaluatedState`, repr of the field), 64 entries (a field sweep has 33; a call keeps the fits it needs even when it has more than that). The caller's rays
only evaluate the polynomial (`SlopeFit.slopes`, tensor form, faster than building every term). `path_correction`
takes `lights`, not `arrived` and `wavelengths_nm`.
W: the phase of a ray moved with the other rays traced with it (by the fit's tolerance, 2e-4 waves, and by far more
for a fan alone: a line of rays does not fix a 2-D fit), so the evaluation had to trace fans together with the
full set. Rob: unbiased, low-noise comparison of designs; no per-caller dependence.
Numbers: probe `ideal_lens_behind_aberrated_singlet` per-ray rms difference from Zemax mode 1 at 0, 5, 10 deg:
unchanged, 0.00007, 0.029, 0.243 waves (tangential fan 0.0001, 0.0003 at 5, 10 deg; a sagittal fan traced alone now equals
its value in the full set to 1e-9 mm). Cold `trace_wavefronts` time (fit not remembered), 65 / 33 rays across:
fold_SMOD45 (5 fields) 40 / 18 -> 39 / 21 ms, Galilean 30 / 12 -> 20 / 12, Keplerian 43 / 16 -> 25 / 16, the probe
288 / 112 -> 114 / 85 ms (it needs degree 14); remembered, a repeat is faster still. Evaluation (compare on every
ideal-lens design, analyze + compare SMOD4.5, scan_and_tube_lens, scoreboard): every number moved by 5e-6 or less,
scoreboard unchanged; the probe's compare takes 17 s, was 108 s.
N: the off-axis difference (0.029 / 0.243 waves, an x^2 and x^2 y term in lens coordinates about the chief ray,
cubic in the field, zero on the tangential fan) is Zemax's integration path through a non-conservative field, not a
RaCr error: nothing in 261204's list reproduces it, and RaCr's straight line from the lens's axis point is as
defensible a choice. The probe's all-rays and sagittal rows stay partial/fail on the evaluation side.

### 261204 Ideal lens behind an aberrated beam: converged fit, origin at the lens axis (#233)
D: `c.ideal_lens_path`: the slopes' polynomial is Chebyshev, of the lowest degree (<= 16) that follows them to
1e-7 mm of phase (`_fit_slopes`; was fixed degree 4, which left 0.56 waves of Zemax's 58 on axis); the line
integral starts at the lens's axis point where the beam covers it, else at the beam's middle (was always the
middle). Probe `ideal_lens_behind_aberrated_singlet`, per-ray rms difference from Zemax's mode 1 at 0, 5, 10 deg:
0.556, 0.567, 0.679 -> 0.00007, 0.029, 0.243 waves (tangential fan 0.0001, 0.0003 at 5 and 10 deg; all the rest is
sagittal, an x^2 y term growing as the field cubed). Evaluation scoreboard (round-2 branch): probe RMS wavefront
against field and the tangential fan fail -> partial, nothing else changed verdict (fold_SMOD45 per-ray 0.0244 ->
0.0236 at 10 deg, Keplerian 0.0241 -> 0.0205, Galilean unchanged, SMOD4.5 within 1e-4 waves).
W: the 0.079 / 0.33 waves that degree 10 left off axis are not the fit (10 and 14 agree to 0.0004). They are the
path: the change in direction cosines has a curl once the light is aberrated, so the phase the lens adds
depends on the line it is integrated along. Tried against the probe's Zemax per-ray OPD (all rays, 5 and 10 deg):
straight lines from the middle 0.079 / 0.330, from the chief ray 0.073 / 0.303, from the vertex 0.029 / 0.242;
x then y 1.2 / 2.8, y then x 0.57 / 1.4; a line along the pupil radius from the chief ray with real rays traced
along it (Chebyshev in the line parameter) 0.07 / 0.28; the least-squares potential of the change (no path at all)
1.5 / 3.5; the ray's own arriving slope held fixed 200 waves; any single starting point of straight lines at best
0.020 / 0.133 (not a real point of the lens); the pupil radius from a different pupil point 0.020 / 0.136; a dogleg
vertex -> (0, a y) -> ray at best 0.025 / 0.19 (a = -0.1 to -0.2); the reference sphere: Zemax's exit pupil distance is
RayCrafter's (30.68549 mm), and its radius would have to be 31.8 / 34.2 mm to cancel the difference at 5 / 10 deg
(and still leaves 0.025 / 0.20). What is left is an x^2 y term in the pupil (it vanishes on the tangential fan, as it must by symmetry), so
it is Zemax's path, not documented, and not found.
W: the vertex as origin only where the beam covers it: for a beam 10 mm off the axis (Galilean telescope after the
first lens, radius 2.9 mm) a line from the vertex runs through slopes no ray gives, and its per-ray phase is
0.06 (clamped to the beam's edge) to 0.11 (the vertex itself) waves off Zemax, against 0.023 from the middle.
N: left: probe 5 and 10 deg still fail (0.029, 0.243; partial is 0.02). Zemax's path needs a Zemax run that records
the lens plane (ray intercepts and the phase added at the Paraxial surface, not only the OPD at the image).
X: the degree 4 and middle-of-beam origin of 261203 (#217).
`degree_check` of evaluation's `opd_probe` sets `POLYNOMIAL_DEGREE` (now the highest degree allowed, no longer
the degree used).

### 261203 The PSF sums the sphere's wavelets, not plane waves along the rays (#198)
D: `PupilWave.intensity` (so the PSF picture and the Strehl peak) takes each ray's direction as
that of the line from its point on the exit pupil's reference sphere to P (`wavelet_l/m`,
`psf_cosines`): the Huygens integral of the phases on that sphere. `cosine_l/m` (the ray's own)
stay for the RMS wavefront's tilt, the MTF, NA and best focus. `compute_psf(state, pixel_um)` /
`Bench.psf(pixel_um=)`: the picture on a grid of that pixel with P in the middle one, and
`strehl_on_grid` its largest pixel, which is how Zemax's Huygens PSF reads its Strehl ratio.
Rob: match Zemax, physically right.
W: Zemax's Huygens PSF of `fold_periscope` and `fold_out_of_plane` (2 deg, an even number of
mirrors) agrees with it to 0.003 over its 128 x 128 grid, against 0.040 with the rays' own
directions (the image was 8 um too near the axis). The two differ by the ray's transverse
aberration over the pupil distance, so only where the spot is large against it (60 um at 39 mm
here); every other design's PSF agrees to 0.005 either way. The phase at P is that on the sphere
either way. The tilt behind the RMS stays in the rays' cosines: Zemax takes it out in pupil
coordinates, which the rays' cosines match better than the sphere's would (0.353 / 0.209 against
0.343 / 0.198, for Zemax's map 0.347 / 0.207).
N: what #198 found in Zemax, none of it copied. (1) Its Strehl is the largest pixel of its PSF
grid: `cut_cone_object_point` 1 mm, our PSF equals Zemax's pixel for pixel (0.1334 on the chief
ray's pixel, 0.133 in Zemax), but its peak, 0.172, falls 0.9 um between 2 um pixels. (2) Its
Huygens PSF sums over the reference sphere of the opposite sign (its Wavefront Map and OPD are
right) whenever its reported exit pupil position is positive: `fold_one_up`, `fold_one_away`,
`fold_clipping_mirror` (one mirror: +39 mm, though the pupil is real) and
`immersion_object_under_coverslip` (+1.4 mm, virtual) agree with us to 0.002 to 0.006 over the
grid with the sign reversed, and not otherwise; where it is negative (`fold_periscope`,
`fold_out_of_plane`, -39 mm) to 0.003 as it is. So the same optics give Strehl 0.089 through two
mirrors and 0.077 through one. Reversed, our Strehl: `fold_clipping_mirror` 2 deg 0.157 (Zemax
0.157); as we sum it 0.2383 (was 0.2012); `fold_one_up` 0.0903 (0.0898); coverslip 0.954 against
0.961 (0.962 reversed).

### 261203 A cut beam's Strehl: 0.238 is the Huygens sum; Zemax's map and FFT PSF (0.209, 0.211) are not (#198)
D: no change to the PSF. `fold_clipping_mirror` 2 deg (a mirror 40 mm before the second lens
cuts the pupil to 47.5 %, as Zemax's rays: 13274 of 27937) was 0.201 with the rays' own directions
and is 0.238 with the sphere's wavelets; Zemax's Wavefront Map gives 0.2095 by direct pupil
integration (peak of the padded FFT of its map, 1387 pixels; 0.2057 from its 13274 rays' OPD), its
FFT PSF 0.211, its Huygens PSF 0.157 (sphere sign, #84). `test_psf_cut_beam.py`.
W: (1) against Zemax's Huygens grid of this very field, with its sphere sign: own directions 0.180
and a grid 0.077 away, wavelets 0.158 and 0.0055 (`fold_one_up`: 0.0341 -> 0.0033). (2) The exact sum
of spherical wavelets (1/r, true distances) over the same sphere points gives 0.2383 as the
plane-wave sum does. (3) Moving the sphere's centre by 0.02 to 0.1 mm leaves the wavelet sum at
0.2383 and swings the own-direction sum over 0.169 to 0.272 (0.2384 once the centre is the PSF's
peak): the rays' own directions depend on an arbitrary point, the wavelets do not. (4) Zemax's own
rays and OPD (`rays_at_image.csv`; its OPD is minus our phase to 5e-8 waves at equal px, py)
through the same sum: 0.233; linear in px, py 0.206 (what its map and FFT PSF assume: the pupil
index linear in the direction cosines; the plane-fit residual of its L, M is 0.0093 here, #86,
#199). (5) Not the cause: 32 to 256 rays across (0.2368 to 0.2383), a Jacobian weight (the area of
sphere each ray stands for: +0.003 to +0.007, away from Zemax), the sphere's centre.
N: the sum still depends on the sphere's radius for a cut beam (R = 39 mm 0.238, 60 0.220, 100
0.207, infinite 0.190; `fold_one_up` 0.090, 0.096, 0.097, 0.096): the geometric wave on a sphere is
sharp-edged only where the cut is at the pupil, and this cut is at the mirror, 280 mm from the
stop, so neither the Debye sum nor Zemax's FFT has the true edge (Fresnel width of order 0.4 mm
of a 1.9 mm pupil). Strehl 0.21 to 0.24 is what the geometric models give; Zemax's Huygens with
the right sign is expected near ours, not near its map. A test that needs Zemax: `fold_periscope`
with a clipping mirror (two mirrors, so its Huygens sphere has the right sign). The L, M of Zemax's
rays at this field are minus ours at the same X, Y (one mirror): it takes the pupil to be behind
the image (+39 mm).

### 261203 Zemax's FFT MTF against ours on fast aspheres (#199)
D: no change to `c.mtf`. W: the MTF rows of the aspheres and fold_SMOD45's growth with field
angle are Zemax's FFT method (pupil index taken as linear in l, m): reproduced on our own
wavefronts to 0.002 to 0.005 with no tuning; unchanged by 129 to 513 rays, oversampling 2 or 4,
the sphere (#219) and #198. The difference tracks how far Zemax's own L, M depart from a plane in
px, py (`rays_at_image.csv`: 0.012 for ACL2520U 0 deg, 0.024 at 1 deg, 0.011 Edmund 1 deg,
0.0057 AL2550G; designs under 0.003 differ by under 0.002). X: the index-linear MTF as our method (matches Zemax, loses tilted fields and cut
pupils); weighting by the pupil's area in (l, m) (nearer the Debye sum, 0.07 worse against Zemax for an ideal lens on
axis). N: not explained, fold_SMOD45 10 deg sagittal: index-linear 0.068 against our 0.097 (the
tangential one is explained, 0.0856 -> 0.0138); the Debye sum disagrees with both there by 0.12 to
0.16. Proposed in the evaluation: compare with Zemax's Huygens MTF where the nonlinearity is over
0.005.

### 261203 Seidel, wavefront map and OPD fan, encircled energy, incident angle: report only (#229)
D: four Zemax analyses we lacked go into the web report and `PLOT_KINDS` only; no window tab yet.
W: Rob's choice; where they go in the window waits on the layout question (#230).

### 261203 Seidel signs: Optiland's turned round to Welford's (#229)
D: `c.seidel` gives minus OL's `third_order()` sums, so S1 > 0 for a simple positive lens.
W: OL's sums are minus Welford's (S4 = -H^2 phi/n, CL = -h^2 phi/V on LA1509-A); Zemax and the
textbooks use Welford's. Not yet compared with Zemax itself (#232). Rob agreed.

### 261203 Seidel refused for designs with an ideal lens (#229, #232)
D: any ideal lens on the bench gives a reason, not coefficients.
W: OL gives its paraxial surface no third-order terms, so the sums would be silently wrong.
Adding a perfect lens's thin-lens terms is left to #232. Rob agreed.

### 261203 Wavefront and RMS wherever the image plane is; PSF only where the rays can follow (#218)
D: `c.wavefront` no longer refuses the wavefront, RMS and sweep for a non-collimated output with the
image plane far from any focus (`has_image` false): they are Zemax's, defocus included. The PSF and
Strehl are tried and refused with `OUT_OF_FOCUS_PSF_REASON` (RMS still given) where the 129-ray grid
cannot follow the phase (`LARGEST_PHASE_STEP_WAVES`). Collimated outputs keep the plane-wave form;
the MTF's "far from any focus" refusal is unchanged. Rays that miss the reference sphere get no
sphere term (Zemax's); a beam's pivot is honoured when finding the exit pupil. Decided by the
/zemax-loop worker on Rob's "compute it as Zemax does"; Rob to confirm.
W: relay_custom_spha RMS 139 -> 7.642 waves (Zemax 7.613, map; 7.660 its operand), per ray 1e-4
waves; twinkle_collection per ray 0.0006 to 0.006 waves of 300 to 1160 at 0 to 8 deg, map RMS 0 deg
310 against 303, 8 deg 760 against 771 (a 65 grid on a step of 1700 waves at the sphere's edge).
Rejected: raising the collimated limit, or a sphere about the virtual focus (neither is what Zemax
does, and the 1000 urad rule would still leave an in-between output). A plane across the ray for
misses (the old fallback) was 9 % off on the relay.
N: Zemax makes the PSF refusal moot there (no Huygens PSF asked); `compare_raycrafter` still reads
the PSF's refusal as the wavefront's (evaluation change proposed in #218).

### 261204 What Zemax's Paraxial surface adds, from its own lens-plane numbers (#233)
D: no code change to `c.ideal_lens_path`: the 0.03 / 0.24 waves (5 / 10 deg) stay. Zemax run 5
(`rays_at_paraxial_surface_3.csv`: 4921 rays a field, intercepts, directions and OPTH before and after
the lens; mode 0 too) was analysed; test with a fan of its numbers added (`test_ideal_lens_path`).
W: verified exactly: the bending is n' (slope after) = n (slope before) - (x, y) / f (3e-16); the added phase
is OPTH after - OPTH before - the distance travelled (air 1.0), and with it Zemax's image OPD is rebuilt from
its path at the lens (plus straight propagation to the image and the exit-pupil sphere about the chief
ray's image point, radius sqrt(exit pupil distance^2 + chief height^2)) to 4e-12, 5e-7, 3e-5 waves at 0,
5, 10 deg, so this is the phase that enters the OPD. Found: it is exactly 0 at the chief ray of every
field (not at the lens vertex); its gradient equals (L' - L, M' - M) (the change in direction cosines)
to 1e-7 mm per mm on axis and 1.7e-4 / 2.9e-4 (5 deg), 4.0e-4 / 6.8e-4 (10 deg) off it, all of it
perpendicular to the line from the vertex but for a x^2 y term; on the tangential fan it is exact. Zemax's
path_before + gap is the arriving wave's OPL W with grad W = (L, M) to 1e-7, so phase + W is a
potential of the leaving direction cosines. It is not a local function of a ray's intercept and
direction: own arriving slope held fixed (the ideal-lens formula with the ray's own direction) is 0.1 mm
(200 waves) off on axis; slopes growing linearly from the axis 0.013 mm; the plane-wave potential
D0 - D - L.r likewise; mode 0 is not Optiland's formula nor any of these either (it differs from
mode 1 by 0.04 mm at the edge on axis). On axis it is the radial integral of the change to 1e-7.
Off axis it equals the straight-line integral from the vertex (less its value at the chief ray) to
0.029 / 0.243 waves, and none of the following does better: lines from one point (best 0.020 / 0.133,
the point not on the lens), lines radial in the pupil or in the coordinates of the surface before, in the
directions before or after (from the chief ray, or from a best origin: residual in the gradient
along the line 2e-4 to 5e-4 against 4e-7 on axis), x then y, y then x, tangential axis then an arc
about the vertex or chief (5 to 13 waves), the mean over 120 starting points (0.45 / 1.2), a
discrete chord sum along the hexapolar spokes (2.7e-4 mm on axis), least squares in lens or pupil
coordinates (1.5 / 3.5), the derivative in px or py alone (1.4e-3 against a phase slope of 1.8).
N: the rule is therefore a path integral close to straight lines from the vertex but not any family
above; Zemax's source is closed. Left for Rob: ask Zemax (or find the documentation of the Paraxial
surface's OPD mode 1) how it integrates; or accept 0.03 / 0.24 waves as a tolerance reason in
evaluation (Zemax path, 52 and 42 waves of OPD). The all-rays and sagittal rows cannot reach 0.005.

### 261204 Energy-conserving pupil amplitude in the PSF, Strehl and MTF (#236)
D: `PupilWave.psf_ray_weights` = amplitude x sqrt(J / N^e) in the PSF sum and
`PupilWave.cosine_amplitude` = amplitude x (J N^e)^-1/2 for the MTF's pupil (`c.pupil_density`),
J from the rays' own cosines on their grid. e = `OBLIQUITY_EXPONENT` = 0 (thin screen); the scalar
Debye integral is e = 1. Strehl search centres and the encircled energy's Parseval integral
follow the new weights. RMS wavefront, tilt and best focus keep the brightness only.
W: the PSF summed equal-amplitude rays (1 / J in (l, m)) and the MTF an even pupil (J^0); at NA 0.64
an ideal lens has J over 2.8x. Axis of fold_SMOD45 at 100 cycles/mm: 0.914 -> 0.871 (e = 0), 0.859
(e = 1); Zemax FFT 0.914, Huygens 0.828. e = 1 moves the fast aspheres on axis 0.01 from both
Zemax MTFs (Edmund67248 0.001 -> 0.011), which leave N out, so e = 0 until Rob chooses. J from
the wavelets' cosines was tried for the PSF and rejected: clipped fold relay Strehl 0.1506 against
Zemax's 0.157 (own cosines: 0.157), the wavelets' J carries the transverse aberration twice.
N: the evaluation's rule against Zemax's MTFs must change with this (see #236): no Zemax MTF is a
reference for an ideal lens at high NA.

### 261204 RMS wavefront: tilt removed in the rays' cosines, Zemax's in pupil coordinates (#223 worker finding; no change)
N: US005899585 at 21.6 mm (47 % of the pupil stopped): RayCrafter 2.457 waves, Zemax's wavefront map 2.323, the same plane in RayCrafter's own OPD 2.328.
Per-ray OPD is not the cause (RMS to chief 3.031 against Zemax's 3.029; the through-ray masks at Zemax's 331 pupil points are identical). `PupilWave._tilt_fit` fits the
plane in the rays' image-space cosines (wavelets' cosines: 2.392), which carry the wavefront's own slope; Zemax fits it in normalised pupil coordinates.
At 15.12 mm the two differ by 0.3 %, so only a clipped, aberrated pupil shows it. Not changed: it would move every RMS wavefront number; Rob to decide (#219?).
N: Rob decided the same day to switch; measured on the evaluation, only the collimated case follows (see "Tilt: pupil coordinates for a collimated output only").

### 261204 Footprint diagram: a standard analysis on any surface (#238)
D: `c.footprint_diagram` is Zemax's Footprint Diagram, for any surface chosen from a list, with a
tab of its own (drop-down, legend, clear aperture, Zemax's numbers); the old "Footprint" tab is the
"Field of view" tab (plot kind `footprint` keeps its name). The back aperture's trace
(`trace_to_surface`) is reused, so both agree; the back aperture tab and right-click stay.
W: Rob: footprint plots must be obvious, not found by right-click, as the SMOD author used them.
Default surface: back aperture, else stop, else the first lens (the implicit stop), else the image.
N: Fields are traced at their own wavelengths; `wavelengths_nm` (API and tool only) traces each at
the ones given. The window has no wavelength choice yet.

### 261204 Footprint diagram draws each field's rim only, as Zemax (#238)
D: Zemax's Footprint Diagram traces rays round the pupil's perimeter only (FootprintDiagram2.png: a ring per field), so the plot, window and report draw the rim rays by default; "Fill beams" (off by default; `fill_beams=True` in `Bench.plot`/`draw_named_plot`) adds the area rays. The area rays are still traced: extremes, max radius and the share inside are unchanged.
W: Rob: on the 4f scan system the points covered the whole area, unlike Zemax's circle at the back aperture.

### 261204 The drawn ring count of a spot is a parameter (#246)
D: `spot_pupil(rings=SPOT_RINGS)`, `trace_fast(spot_rings=)`, `refit_sparse_spots(rings=)`, `Bench.spots(rings=None)`; the GUI default stays 6 (127 rays).
W: Zemax's spot plots use 10 rings (331 rays) so dots did not line up and only rings 3 and 6 paired with Zemax's 5 and 10. Drawn rays have area 0, so RMS and centroid are unchanged by `rings` (tested).
N: only `Bench.spots` exposes it; other analyses keep 6. Ring r has 6r points from angle 0, as Zemax's and evaluation's `hexapolar_index` (checked against a Zemax rays_at_image.csv).

### 261204 Tolerancing scores builds with RaCr's own wavefront (#252)
D: the criterion is the worst Strehl ratio over 13 field points (+-x, +-y, diagonals, from the
largest field) from `c.wavefront` (equal-area pupil grid); the IP is refocused around each build's
own focus; a shimmed gap stays above a physical minimum; the x/y twins of the holder spec are
computed once.
W: the issue (and its prototype's pitfalls): the report must agree with the window; a fixed
refocus window and rim-heavy hexapolar sampling gave wrong yields; inverse sensitivity is slow.

### 261204 Compensators, draws and the verdict of tolerancing (#252)
D: the IP is put at the minimax of the Marechal estimate over the fields; a shimmed gap minimises
the mean wavefront variance (+-2 mm, >= 0.1 mm from touching; auto-pick needs a gain of 0.01).
Focus travel is measured from where the build puts the IP. Monte Carlo errors are uniform within
+-tolerance. Without a Monte Carlo, build = design - RSS of the losses at tolerance (x, y each).
W: Rob delegated the choice (261204). Minimax protects the worst field; a mean is smooth to search.

### 261204 Tolerancing defaults and thresholds (#252)
D: 500 builds, seed 1, Strehl drop 0.02, decentre 50 um, tilt 3', gap 50 um; holder search to 16x
the tolerance; verdict excellent / good / fair at p10 >= 0.9 / 0.8 / 0.6, "take care" below 2x;
non-Thorlabs lenses get the same figures marked "assumed"; Strehl at 33 pupil samples, 129 if steep.
W: Rob delegated the choice (261204). Typical catalogue and holder figures; 0.8 = Marechal.

### 261204 A Zemax ray fan loses the first open point after a stopped ray: no RayCrafter change (#258)
D: nothing changed in the fan. twinkle_collection at +-8, +-10 deg and US005899585 at 21.6 mm end 0.01 to 0.03 of the pupil from Zemax's at the low end only (and the +-8 windows are not mirror images in Zemax) because Zemax draws fan point k only if rays k and k-1 are both unvignetted. This reproduces all 11 fans of both designs, every blank and every drawn point.
W: not the aiming (RayCrafter's and Zemax's fan errors at the same py agree to 0.2 nm, 3e-7 um at +-10 deg) and not a rim (all 5044 hexapolar rays at +-8 and +-10 deg have the same stopped status as Zemax's `vignetteCode`; `vignetteCode` is only 0 or 1, not the surface, so Zemax's own stopping surface cannot be named). RayCrafter's ends are the filter's rim (surfaces 12 and 13) at one end and the 2.5 mm image opening at the other. The comparison must allow for the dropped point (evaluation side).

### 261204 The source's placing is toleranced, as "element -1" (#254)
D: the scanner / input beam / object gets decentre, tilt (about where its light crosses the source
plane) and distance to the first lens: defaults 0.1 mm, 5' (1.5 mrad, two irises 200 mm apart),
0.5 mm; one included kind "source"; n/a for stop-filled beams, an object's tilt, a source on the lens.
W: Rob asked for it (#254); the other left-out errors were dropped. Moving the light, not the lenses
and IP, keeps every effect measured against the detector. Defaults chosen by me (delegated).

### 261204 Tilt: pupil coordinates for a collimated output only; plane across the chief ray (#243, #219)
D: Rob: "Yes. switch to Zemax." (#243, #219). A collimated output's phases are on a plane across the chief ray
(`_on_plane_across_chief_ray`) and its tilt is a plane in pupil coordinates (`PupilWave.tilt_in_pupil`, set by
`against_plane_wave`). Where there is an image the tilt stays a plane in the rays' cosines.
W: Zemax's own RMS operand: focused designs match the cosine plane to 0.15 % (AL7560 1 deg 6.5595 against 6.5700;
pupil plane 6.8737), so switching them too (the first build) made five scoreboard rows worse (partial to fail: Galilean
and Keplerian with eye, three aspheres, ideal_lens_behind_aberrated_singlet). Collimated Keplerian, 0.75 / 1.2 / 1.5 deg:
2.344 / 5.749 / 8.349 -> 2.3147 / 5.693 / 8.316 (Zemax 2.3187 / 5.7018 / 8.3290; 129 grid, 2.3164 at 257).
The US005899585 21.6 mm "Zemax 2.323" is the evaluation's own pupil plane fitted to Zemax's map (Zernike listing
2.290), not the operand; RayCrafter keeps 2.457 there (cosines). Rob to confirm the split.
X: 261204 RMS wavefront: tilt removed in the rays' cosines (the "no change" entry above, #243 as filed said switch all);
the plane across the beam of 261130 (collimated Strehl).

### 261204 RMS wavefront over a cut pupil: edge rays and the exact integral of a linear wavefront (#261)
D: where a rim cuts the pupil, `trace_wavefronts(edge_rays=True)` (used by `compute_psf` and `compute_wavefront_map`
only) traces rays on the edge of the light and integrates the wavefront as piecewise linear over the lit triangles
(`c.rim_quadrature`, `PupilWave.nodes`); the PSF, MTF and sweeps keep the grid. Worker's choice, Rob to confirm.
W: the grid's staircase put the rim to a cell: 15.12 mm 0.9959 (65) vs 1.0124 converged, -1.6 %, and the sign and size
depend on where the grid falls (phase average over shifts = converged; the box-anchored phase is the minimum), so
more rays only converged slowly. Now 65: 1.0146 map (+0.2 %), 1.0131 reported at 129 (+0.07 %); 21.6 mm 2.4586 / 2.4567
(converged 2.4561). Cost 0.2 s a cut field (bisection: 6 launches), so it is not in sweeps.
N: rejected: cell-centred or shifted grids (the same noise), row or column trapezoids with exact ends (tips where the
rim runs along the rows), lumped weights alone (overestimate a steep rim by +1 % at 65), centroid rule alone
(interpolation error of a balanced aberration: cut_cone -1.5 % at 33). Only the lumped plus centroid blend that is exact for
linear wavefronts stays (error at 65 under 0.3 % on every cut field of the evaluation but twinkle_collection, whose
wavefront jumps by thousands of waves from ray to ray at any grid and is left as it was).
N: `c.wavefront` is now about 1160 lines (941 before): `PupilWave` (with `nodes`, `ChiefRay`) and the edge-ray code belong together and
share `_trace_lights`; splitting `PupilWave` out of it is a separate refactor.

### 261205 A blocked chief ray is still the wavefront's reference; the step far from focus is Zemax's (#235)
D: `c.wavefront._trace_lights` takes the reference (sphere centre, zero of the phase, direction) from the chief ray
even where an aperture blocks it (Optiland keeps tracing a blocked ray); the mean of the rays through only if the
chief ray misses a surface (non-finite). The step where rays leave the exit-pupil sphere (#218) is kept: no change,
no continuity fix. Rob: match Zemax; unbiased, low-noise comparison, not exact agreement.
W: twinkle_collection +-10 deg (chief ray blocked in both): per-ray phase against Zemax's `opd` 1412 waves rms off
with the mean of the rays, 0.0026 with the chief ray; fitted map RMS (513 grid) 582.5 -> 510.1. At 0, 4, 6, 8 deg RayCrafter
traced at Zemax's own 64 x 64 map nodes (entrance pupil px = (column - 32) s, py = (row - 32) / 31, s = 1/31 at 0 deg and
2.9/31 at 10 deg: the map is drawn over the exit pupil's footprint) gives the node values to 0.001 waves (0.025 at worst) and
the fitted RMS to 1e-5 of Zemax's: 302.60, 409.38, 568.89, 771.16, 527.85 (10 deg) against Zemax's 302.60, 409.38, 568.89,
771.17, 527.85. So the physics is Zemax's and what separates the evaluation's numbers is the sampling of a step of R = 0.93 mm
(1700 waves): converged RMS (513 to 2049 across) 308.0, 401.1, 576.3, 771.7, 510.1 at 0, 4, 6, 8, 10 deg, Zemax's grids
-1.8, +2.1, -1.3, -0.1, +3.5 %; shifting a 64-grid by up to half a cell moves the RMS by sigma 0.9, 1.2, 0.9, 0.6, 1.9 % (0 to
8 deg 65 across: -0.7, -0.6, -1.1, -0.4 % from converged, our own noise). Zemax's numbers there are the noisy ones.
X: 261203 "Wavefront and RMS wherever the image plane is": with a chief ray blocked the reference was ours, not Zemax's.
N: the evaluation's "RMS wavefront against Zemax's Wavefront Map" on twinkle_collection cannot pass a 1 % rule at 64 x 64
whatever RayCrafter does (not implemented here; evaluation side: not comparable, or compare the maps node by node).
Other designs: only twinkle_collection and twinkle_excitation (1e-6 of RMS) change.

### 261205 RMS wavefront of an apodised beam is weighted by amplitude, as Zemax's (#244)
D: `PupilWave.without_tilt`, `nodes` (so `rms_waves` and the map's RMS), `best_focus_offset_mm` and `compute_wavefront_map`
count each ray by its amplitude (sqrt of brightness), not its brightness. Strehl, PSF, MTF and the RMS spot keep the light. Rob chose Zemax's convention.
W: Zemax's RMS wavefront (centroid) from its own rays: Gaussian no_stop 0.1042 (amplitude 0.1050, intensity 0.1108, unweighted 0.0980), overfilled 0.1378
(0.1381, 0.1419, 0.1340), SMOD4.5 0.85 um 10 deg 0.1637 (0.1631, 0.1525, 0.1671). The issue's first proposal (unweighted) does not match.
X: 261204 "Energy-conserving pupil amplitude" (RMS wavefront, tilt and best focus keep the brightness only): they now keep the amplitude.
N: RayCrafter, SMOD4.5 0.85 um, 0 / 5 / 10 deg: 0.0094 / 0.0349 / 0.1451 -> 0.0089 / 0.0384 / 0.1538 (Zemax 0.0090 / 0.0391 / 0.1637).

### 261205 The scan mirror in relative illumination and the teaching overlays (#134)
D: with the scan mirror on, the relative illumination launches the beams as the mirror sets them (its face as seen at each angle is the aperture, an underfilled laser the laser cut by the face) instead of aiming a copy at a stop, and the overlays' chief and marginal rays are the mirror's beams drawn from the face. Rob decided to fix both (2026-12-05).
W: the fields cannot fill the stop while the mirror is on, so the aimed copy ignored it. RI of a thin lens is now (cos(a/2) - sin(a/2)) cos^3(a) for an overfilled 45 degree mirror (`test_scan_mirror`); the sweep covers positive angles only, so the wider beam at negative angles is not shown. Share transmitted, MTF, PSF and the rest already launched as described. Image simulation images a scene, so it takes the mirror off on purpose; Seidel's stop stays the filled stop or the first lens (no pivot, as before).

### 261205 Image simulation and Seidel follow the evaluation plane (#249)
D: image simulation is imaged at the EP (inside `prepare_image_simulation`, so the window, tools, `Bench` and plots all follow); Seidel sums at the EP are over the surfaces in front of it, the pupil, stop and full field those of the whole design, so with the plane behind the last lens they are the design's own and they do not change as it moves along a gap. Rob decided to fix both (2026-12-05). The detector and footprint diagram stay at the image plane.
W: a surface's Seidel coefficient depends only on the surfaces before it; the cut-off optic would have lost a stop behind the plane, so the whole design is built and its rows kept. A stop behind the plane aims the image simulation's light too, so its copies carry the change to `whole_design` (`_replaced`: before, `replace` left the aimed copy with the original fields and source plane). The Seidel plot says "Sum to the plane".
N: an ideal lens behind the plane no longer refuses Seidel (only those in front do).

### 261206 Seidel adds an even asphere's r^4 term (#237)
D: `compute_seidel` adds 8 A4 (n' - n) h^p hbar^q to the rows' S1, S2, S3 and S5 for each even asphere, over Optiland's sums.
W: OL's third-order code uses only the conic constant, so S1 was wrong by the whole r^4 term (AL2550G: -0.110 against Zemax's -0.0275; behind the stop S2, S3, S5 too). Done here, not by changing K to K + 8 A4/C^3, because that has no value on a flat aspheric face. All nine asphere designs in the evaluation now agree with Zemax's per-surface table to the 6 printed decimals. Remove `_asphere_terms` when the OL fix (evaluation patch `seidel_asphere_terms`) is released and pinned.

### 261206 Vignetting with the evaluation plane in front of the stop (#263)
D: `stop.stop_holder(state)` is the design that holds the stop (the whole design for a cut-off one); `c.vignetting` and `c.image_simulation` read the stop's index and name there.
W: `with_stop_filled` already fills the stop in the whole design and cuts it, so the rays were right, but `_find_illumination` looked for the stop in the cut-off design, where it is not, and hit its own assertion.
N: no Zemax number: the fix only names the stop and lets the relative illumination run; between ideal lenses it equals the whole design's (`test_vignetting`).

### 261206 RMS wavefront of an uncut pupil from polar Gauss-Legendre points (#271)
D: `with_quadrature` traces an uncut, smooth field a second time at `c.pupil_quadrature.polar_nodes` (12 rings Gauss-Legendre in r^2, 36 spokes) and `PupilWave.nodes` integrates the RMS over them, in `compute_psf`, `compute_wavefront_vs_field` and the map's RMS without tilt. The grid stays for PSF, Strehl, MTF and cut or non-smooth pupils. Amplitude weighting (#244) unchanged. Chosen by the worker; Rob has not been asked.
W: the grid RMS was 1.0 to 1.5 % short at 33 across (15 rows partial, evaluation #141 B). 48 x 160 points agree with 12 x 36 to 1e-8 on the default bench, to 1e-5 on aspheres up to 72 waves and US designs; 6 x 16 would do, 12 x 36 is the margin and adds 1 to 10 % to the sweep. Rejected: raising the grid (129 across costs 13 s in the sweep and is still 0.15 % short), edge rays on every field (only fix the rim).
N: `wavefront.py` is about 1270 lines (soft limit ~1000; 1173 before this); the quadrature itself is a separate module. Not split before v0.0.10: when it next grows, move `compute_psf` and `compute_wavefront_vs_field` (the results, not the trace) to their own module.

### 261206 Seidel allowed with a black box behind the evaluation plane (#276)
D: `_unavailable_reason` refuses a black box only if it is in the cut at the EP (in front of it), as it does an ideal lens; with no EP every lens is in front, so a box still refuses. The rows kept are those in front, so they equal the design's without the box (`test_seidel`: box behind, rows equal; box in front, refused). Report and Bench use `unavailable_reason`, so they follow with no change of their own.
W: Rob approved (2026-12-06, release review of v0.0.10): a box behind the plane is not in the light being summed, as an ideal lens is not.

### 261206 Wavefront autofocus and the tolerancing refocus use the RMS's quadrature (#275)
D: `PupilWave.focus_parabola` (variance a + 2 b t + c t^2 for a plane moved t along the axis, over `nodes`, amplitude-weighted) replaces the tolerancing's own `_focus_parabola` and the ray sum in `best_focus_offset_mm`. `focusing._wavefront_focus_z` traces with `quadrature=True`; `tolerancing.evaluate_build` does too for the refocus, the RMS and the focal surface. Spot-based focus (`FOCUS_ON_SPOT`, the default, through-focus, focal rays, key planes) is unchanged. Rob approved (#275) and confirmed 90daea8 (the tolerancing's refocus counts each ray by its amplitude; this replaces the old rule that the tolerancing and the autofocus stayed on the grid).
W: the autofocus and the RMS the window shows then count the same points: on LB1630-A with a 40 mm beam at 2 degrees the plane moves by 30 um (230.877 -> 230.847), and the grid's offset at the new plane is 28 um where the quadrature's is under 0.1 um. Over the evaluation's 39 RayCrafter designs with a wavefront focus the move is under 3 um on 32, 4 to 11 um on three, and 30 to 67 um on the biconvex and three flipped aspheres (AL7560 flipped 67 um).
N: the offset is exact for a plane wave; the exit pupil's reference sphere moves with the plane, so a RMS re-traced at nearby planes has its lowest point 33 um further on that lens (RMS 0.07 % lower, of 9.8 waves). That was true on the grid too and is not changed here.

### 261206 Tolerancing judges and refocuses at the evaluation plane (#253)
D: where the EP is separate, each build is cut off there (`evaluated_state`, misalignments kept) and scored there; the refocus moves the EP (kept between its neighbours), not the IP; in `perturbed` the EP keeps its distance from the back of the element in front of it, as the IP does from the last (so the error of the gap it is in moves only what is behind it, and gives no focus travel; reviewer's rule, the worker's had it go with that gap). `field_grid` and `_set_gap` use the cut-off design too. Without a separate EP nothing changes (checked bit for bit). Lenses behind the EP have 0 sensitivity (the result's notes say so). Rob asked for this (#253).
W: the analysis perturbed `evaluation_z` but never judged there, so an intermediate-image design was scored at the wrong plane.

### 261206 The tolerancing EP goes with the lens behind it again (#253)
D: `perturbed` carries a separate EP with the element behind it (`_evaluation_plane_shift`): the thickness and gap errors in front of it, and the gap it is in, move it; the EP keeps its distance from the next lens, so a gap error between two lenses gives focus travel. With no element behind it (EP beyond the last lens) it keeps its distance from the back of the element in front, as the IP does from the last lens. On a face it keeps to that lens (front face of the lens behind: goes with it; back face of the lens in front: stays on that face), so no gap error of either sign puts it inside a lens; touching lenses: with the one behind. Without a separate EP nothing changes (byte for byte, as before).
W: Rob decided (2026-12-06): "Moving with the lens behind makes sense". The tolerance-eval-plane worker had it so; round 15's review (6c50b2f) changed it to the lens in front, because a spacer error behind the EP showed as focus travel.
X: supersedes the reviewer's rule in "261206 Tolerancing judges and refocuses at the evaluation plane (#253)" (EP keeps its distance from the element in front). `test_an_error_of_the_gap_the_plane_is_in_changes_nothing_there` is replaced by `test_an_error_of_the_gap_the_plane_is_in_moves_it_with_the_lens_behind`.
N: review 16: a plane closer to the lens in front than a negative gap error stops on that lens's back face (inside it, the lens would be cut off as behind the plane).

### 261206 The tolerancing refocus iterates until it converges (#281)
D: `evaluate_build` repeats the parabola step while it is above `REFOCUS_TOLERANCE_MM` (1 um), up to `REFOCUS_MOST_STEPS` (12), not three. A build near focus makes one move and stops, as before. If it is still moving after the cap, or an EP cannot go where the step asks (it is kept between its neighbours), `BuildResult.refocus_converged` is False; `to_dict` then has `"refocus_converged": false` (the key is absent when it converged), `MonteCarloResult.unconverged_builds` counts them, and the result's notes say how many builds. Rob: do it (#281).
W: a step is the vertex of a parabola, exact for a small move only: from 26 waves RMS (AC254-100-A, 8 mm beam at 2 deg, 40 mm short) three steps ended 0.34 mm off and worst Strehl 0.475 (151 waves, 80 mm short: 158 mm off). Now 10, 40 and 80 mm short all end within 5 um of the focus. JSON of the default bench and scan lens D (40 builds), with `evaluate_errors`, is identical to dev byte for byte; Monte Carlo of D, 40 builds: 78.8 s before, 76.5 s after (no change: near-focus builds stop after one move).
N: holder-spec builds are not counted in the note.

### 261206 A black box's GDD from its surrogate's path (#289)
D: `central_ray_path` no longer refuses a design with a black box; it lists the box (`BlackBoxCrossing`) with the ray that entered it. `compute_dispersion` adds `Surrogate.group_delay_dispersion_fs2` for it (NaN outside the file's wavelengths, beyond the fitted beam, or with under `INTERPOLATION_FEWEST` wavelengths: each says so). `compute_transmission` and its spectrum say "no transmission data" for a design with a box and give no total. Surrogate files and `whitebox.json.gz` are unchanged.
W: the surrogate's `path` is the phase optical path of the ray between two planes, and GDD = lambda^3/(2 pi c^2) d2P/dlambda^2 holds for any phase path (as for n L in glass): two catalogue lenses' glass sum 4616 fs^2 against 4630 from their Optiland path (`test_black_box_gdd`). On axis at 920 nm: Cousa 4908, LSM04-BB 960, LSM54-850 3049, SL50-2P2 1646 fs^2. Fit noise in the path (0.26 nm) is 3 to 6 fs^2 of GDD. Orchestrator 261206: go ahead after the phase 1 proposal.
N: the central ray only (as for glass); transmission waits for what Zemax gives through a box (evaluation `probe_blackbox.py --transmission`).

### 261206 A black box's transmission is a measured value kept beside its surrogate (#289)
D: `l.whitebox.BOX_TRANSMISSION` holds a whole-box transmission table with its source; the Cousa has 0.86 flat over 800-1300 nm (measured at 910 nm, Yu et al. 2024, Nature Methods, doi 10.1038/s41592-023-02098-1: "86% of 910 nm light transmitted through the objective"; 91 % at 532 nm, outside the range). A design with it multiplies 0.86 into the total and spectrum, the box a row of its own like the GDD; boxes without a value keep "not available". Rob, 2026-12-06: "Use 86 percent it's fine."
W: surrogates carry no loss data and are rebuilt from uncommitted vendor files, so the value sits in a small committed table. Zemax's polarised Transmission analysis of the vendor black box gives only ~47-48 %, about what 18 bare surfaces pass: a Zemax-side limit (the vendor file has no coatings), so it is not used.
N: flat over the range is an assumption (one wavelength measured); the table form takes a measured curve later.

### 261207 Light delivered: of the light the objective collects, the share on the detector (#301)
D: `c.collection` gives, averaged over an evenly sampled object disc (radius of the farthest field point), of the light from isotropic points that the objective (up to the back aperture, else the first element) lets through, the share reaching the detector (else the IP), times the glass and coating losses behind the objective where known. Shown in the report (tile + card), the comparison row, the status bar, `Bench.light_delivered`, `get_light_delivered`; the old "Transmission" is renamed "Glass and coatings" (central ray). Rob, 2026-12-07: "I am only interested in counting rays that were within the collection angle of the objective ... The question is whether the optics downstream of the objective are able to funnel the collected light onto the detector."
W: the old number was one beamlet's coating loss, and the drawn fields may sample the object unevenly; the share of all 4 pi light was the first idea and is kept only in the API (`collected_of_all`), as a bigger NA is known to give more light. The back aperture marks the objective because a first element alone (an ideal lens before its iris) would count the objective's own aperture as a downstream loss.

### 261207 Stage A owns the flat layers above the tissue (2p_tissue_phantom #32)
D: `c.tissue_scattering.escaping_photons` takes `layers_above` and walks each photon through them (`through_layers`: s/p-mean Fresnel at each face, incoherent, TIR where there is no ray); light sent back re-enters the tissue displaced by its runs in the layers and scatters on. `c.scattered_collection` passes the bench's layers up to the objective's front. Coordinator, 2026-12-07, under Rob's standing instruction for routine choices.
W: one face missed the coverslip's back face: Z1 fresnel depth 0 failed (escape +7 sigma, radius D 0.035), and passes with the stack. A stack transmission weight alone overshoots (the reflected light mostly re-escapes, farther out). Stage B stays geometric, so nothing counts twice. Limitations: a far window reflects as if infinitely wide; windows are bare glass (their AR coatings are not used; see #316).

### 261208 No coverslip: the tissue's own face onto the immersion or air
D: Rob 261208: support phantoms without a coverslip. Agent's choices, open to change: traced as the coverslip stack with
no glass (`layers_above` = ((n of the SP gap, WD),)); refused only when the SP gap still holds the medium the phantom put
there (`OS.source_gap_tissue`; not its index or kind: an index-matched immersion runs, a leftover tissue medium of another index is refused); export
metadata names the layers.
W: tests: same arrivals as a 1 nm coverslip of the medium above, fates sum to 1 with escape = hemisphere Fresnel transmission
(air, water), TIR at asin(1/n).

### 261208 Seidel reads a paraxial lens with aberrations (#323)
N: one-line pointer; the decision is in optics.md (261208 Paraxial lens with aberrations). A plain ideal lens is still refused (#232).

### 261208 Seidel getter, waves chart and the scaled-terms note (#323)
D: `Bench.seidel(field_index)` returns the `SeidelResult` (per surface and summed S1-S5, CL, CT in mm; W040..W311 in waves at `wavelength_nm`; `unavailable_reason` instead of raising, as `psf`), `get_seidel` the same via `to_dict()`. A plain paraxial lens still refuses (#232). The report card has a mm / waves toggle for the sums' chart (report3d.md). `SeidelResult.lens_notes` carries the scaled-terms line for the card, the lens panel and `get_seidel`.
W: Rob (#323): see the Seidel terms in the chart; scripts and agents need the numbers; sliders are at the lens rim and full field, the card at the beam's pupil. The window has no Seidel plot (report and `plot("seidel")` only), so nothing to add there; `plot("seidel")` stays in mm (Zemax's).

### 261209 The footprint diagram and Detector tab show the phantom's photons
D: with a phantom, both show its Monte Carlo photons on the surface (`c.phantom_footprint`) as a density image, default
sampling (shares the kept Stage A and OBA rays); the object points' rays are left out, not overlaid (they are its emitters,
not its light). Shares are of emitted photons, geometric, as `c.scattered_collection` (equal to its `PlaceArrival`s).
W: Rob: changing the scattering changed nothing in the footprint diagram; both drew only object-point rays. N: at a
Fourier plane (the relay's back aperture) the shape barely changes with scattering, only the share does; at a field plane
(image) the halo grows.

### 261209 The phantom's scattered light drawn as a 90 % envelope (demo)
D: `c.scattered_paths`: radius holding 90 % of the photons going, up to the OBA of those collected only, behind it of those still going; symmetric about the axis (radius, not y); geometric; no fold mirrors. Agent's choice, open to change.
W: Rob: the side view showed only the ballistic light. All escaped photons in front of the objective would fill the view (most leave at angles it does not take); y percentiles would put the band inside the ballistic marginal rays at a filled pupil.

### 261209 The report, agent tools and status bar follow the light-guide rule (#331)
D: every front end applies `NOT_FOR_LIGHT_GUIDE` as the window does: the report leaves those cards out (one note says why; header indicators of one fld grey), the `get_*` tools answer `{"note": LIGHT_GUIDE_REASON}` (`ct.analysis_tools.not_for_light_guide`), `draw_named_plot` draws only the reason; the spot card, RMS chip and tile, `get_summary["core_image"]` and the status bar give the core image's RMS (no Airy radius or image height).
W: the issue suggested the rule in every `compute_` function; done at the front ends instead (one decorator, one card filter), the night before Rob's demo, with less to break. `Bench`'s analysis methods still return numbers (they call `c` directly). Agent's choice, not yet put to Rob.

### 261209 Release review (0.0.12): one run per key across threads; phantom views
D: `scattered_collection._KeptByBytes.get` keeps a per-key in-flight `threading.Event`: threads asking for a key being worked
out wait for it (a failure lets the next caller try again). `g.phantom_density.PhantomJob` hands the shown result back again when
asked for it while another run is under way (undo mid-run left "tracing…" up). `g.phantom_results` drops a queued run when
the phantom is removed. Docstrings of `set_tissue_phantom` (tool, Bench) say the fields take its wavelength.
W: review: the band, the table and the density views asked for the same Stage A together and ran it up to 3x.

### 261209 A light guide's core is sampled evenly by area (review)
D: `core_sample_points` is a 19-point sunflower (equal areas, equal weights) in place of a hexagonal grid; the fast path's 3 points weigh centre 1/2, rims 1/4 each.
W: the hex grid's rim points hold ~0.61/19 of the area, the centre and inner ring ~1.31/19: equal weights made a uniform 0.2 mm core image 79.5 um RMS, not 70.7 (r/sqrt 2). The sunflower gives the disc's mean r^2 exactly; area weights on the hex grid were rejected as needing a numerical clipped-Voronoi area.
