# files: project files and Zemax ZMX import/export

## Scope
`c.zmx_insert` `c.optiland_json`
`c.project_file` `c.project_elements` `c.project_fields` `c.project_values` `c.zmx_import` `c.zmx_import_grouping` `c.zmx_import_surfaces`
`c.zmx_import_apertures` `c.zmx_import_lenses` `c.zmx_import_fields` `c.zmx_import_stop` `c.zmx_import_object` `c.zmx_import_media`
`c.zmx_import_catalogue` `c.zmx_emitter_points` `c.zmx_media` `c.zmx_glass_range` `c.zmx_errors` `c.zmx_optiland_text` `c.zmx_fold_outline` `c.zmx_fold_angles` `c.zmx_return_tilt` `c.zmx_cube` `c.zmx_galvo` `c.zmx_scanner` `c.zmx_configurations` `c.zmx_plate` `c.zmx_export` `c.zmx_export_fields` `c.zmx_fold_export` `c.zmx_obstructions`
`c.zmx_curved_mirror` `c.zmx_off_axis_mirror` `c.zmx_toroid` `c.zmx_cylinders` `c.zmx_reimport` `c.zmx_out_of_order`
`c.zmx_virtual_stop` `c.zmx_thickness_solves` `c.zmx_system_lines`
`c.zmx_plate_export`; the Bench file methods are
`raycrafter.design_files` (scripting.md); File menu is `g.file_actions`.
Tests: unit `test_project_file` `test_zmx_import` `test_zmx_unfold` `test_zmx_export`
`test_zmx_fold_export` `test_zemax_values` `test_zmx_left_out` `test_zmx_reimport`
`test_zmx_import_apertures` `test_zmx_import_lens_apertures` `test_zmx_lens_sizes` (#145) `test_zmx_import_object` `test_zmx_front_stop_aiming`
`test_zmx_media` `test_zmx_glass_range` `test_zmx_galvo` `test_zmx_plate` `test_zmx_twinkle_excitation`
`test_zmx_curved_mirror` `test_zmx_off_axis_mirror` `test_zmx_export_fields` `test_zmx_scanner` `test_zmx_out_of_order` `test_zmx_configurations` `test_zmx_system_lines`
`test_plate_tilt_files`, `test_zmx_cube` (its independent trace of a file, rims included: `tests/zmx_in_space.py`), `test_zmx_insert`, `test_zmx_thickness_solves`, `test_obstructions` (ZMX section); gui `test_files`.

## Map
- `core/default_design.raycrafter` (package data): the design every new `OpticalModel` starts with
  (so `Bench()`, the MCP headless model and a fresh app launch too; one ACT508-200-A, three 25 mm beams,
  image plane in focus). `OM.__init__` reads it with `read_project` (`DEFAULT_DESIGN_FILE`, ~1 ms; re-save
  it when the format changes): untitled, counts as saved. `OpticalModel(empty=True)`, `Bench(empty=True)`, File > New
  and Help's example submenus are the empty bench / examples. A catalogue without `DEFAULT_LENS_PART` starts
  empty. `MW()` with no model opens it as saved (no autofocus); `MW(model)` autofocuses unless
  `focus_on_start=False`. Tests that need the old single lens at z = 100 use `tests/act508.py`.
- `c.zmx_insert` (#479): File > Insert custom optics, `Bench.insert_from_file`, MCP `insert_from_file`.
  `part_from_file` runs the ordinary `load_zmx` and returns its elements as a `UserPart` (not
  saved), named after the file; fields, SP and IP are dropped, scanning mirrors refused. An
  Optiland JSON file goes through `c.optiland_json` (Optiland writes it as a ZMX first), which
  refuses what that writer cannot name and apertures RC has none of (round and rectangular are read).
- `c.optiland_json`: `read_optiland_json` (file -> `Optic`), `write_zmx_from_optic`,
  `import_optic` (an `Optic` -> `ZmxImport` by a temp ZMX; also `c.examples`' Optiland samples),
  `ray_semi_apertures_mm` (each surface's reach of the rim rays of every fld and wavelength, as
  Zemax's automatic semi-diameter; Optiland writes no `DIAM`, so the import gives 12.7 mm).
- `c.project_file`: `.raycrafter` JSON (`raycrafter-project`, `FORMAT_VERSION` 35, user parts 13).
  Reads only the current version (`_check_version`; older: "save it with RayCrafter 0.0.15
  first", #341); a design key missing from a file takes its value from `ADDED_DESIGN_KEYS`; one in
  `LEGACY_DESIGN_KEYS` (the removed `scan_mirror`, #482; also `scan_mirror_enabled` in a guide's `light_before`) is read and
  dropped, with a `Project.notes` line if the mirror was on. A
  refused file written by another RayCrafter gets "update RayCrafter" added to the message.
  `save_project`/`load_project`, `project_to_dict`/`project_from_dict` (`_design_to_dict`,
  `_design_from_dict`, `DESIGN_KEYS`), `element_to_dict`/`element_from_dict`; `ProjectFileError`.
  `Project.notes`: what was put right on reading (`_drop_fold_mirror_stop`: a flat mirror as the
  stop, as pre-#385 edits left it, loses the role), returned by OM `load_project`, shown in the
  status line and the `load_project` tool's `notes`.
  Holds `imported_from` (the embedded ZMX + bench as imported), the EP (`evaluation_plane_separate`,
  `evaluation_z_mm`, `_read_evaluation_plane`, #245), `tolerances` (`c.tolerance_set`, by element
  index as ids are not saved; null = the defaults, #252), `colour_rule_automatic` (#284),
  `tissue_phantom`/`emitter` (null for none; with a phantom the emitter is always written out) and `source_medium_before_phantom`
  (`c.phantom_settings`, 2p_tissue_phantom #13), `light_guide` (checked by `fields_match_guide`,
  #330) with its `light_before` (`_read_light_before`), the detector's `acceptance_na` and
  `acceptance_half_angle_deg` (null for any angle; the second is in `ADDED_DETECTOR_KEYS`, added at
  format 35, #27, so older files load with null) and `housing` and `name` of a custom one (#593, written only if it has them), and `part_number` (`DETECTOR_PART_KEY`, #593: a named detector,
  written only for one, so 0.1.8 opens every other design and refuses this; one not in the list is refused; its size is the list's, not the file's). A `fold_mirror` element has `radius_mm` (null = flat; a
  curved mirror, #373), `conic` and `offset_mm` (a face off centre, #369) and `outline_mm` (null, or a list of [u, v]: a polygon face, #451),
  in `ADDED_FOLD_MIRROR_KEYS` (older files: flat, centred, no outline); an `aperture` has `rectangle_mm` ([width, height] or null, `ADDED_APERTURE_KEYS`, #23; with a `diameter_mm` or `is_stop` refused), a `window` too (`ADDED_WINDOW_KEYS`, its `diameter_mm` then null); `oap_part` (null, or {vendor, part_number} of a catalogue mirror, off axis #481 or on #534: a part not in the catalogue is refused; kept in user parts too) and `scan`
  (null, or `MIRROR_SCAN_KEYS`, #375; `part` {maker, part_number, mirror_index} is in `ADDED_MIRROR_SCAN_KEYS` (#451): older files have null = a plain scanner; a part not in the catalogue is refused). Fields have `scan_angles_deg` (a list, one per scanning mirror in
  path order; `ADDED_FIELD_KEYS`), the design `ignore_field_curvature` (#646; true, false or null = automatic), `scan_pattern` and `fast_scanner` (`ADDED_DESIGN_KEYS`; the fast scanner's element index or null = automatic); `instruments` (#377, `ADDED_DESIGN_KEYS`: []; a list of
  {assembly, kind, inputs}, `c.instruments.instruments_from_file` checks them (with `_checked_recipe`, as for a user part's recipe); an input marked `InputSpec.may_be_absent` (added later, e.g. the Newtonian's `coma_corrector`, #411) may be missing and takes its default, any other missing one is refused; an entry of a kind in `instruments.RETIRED_KINDS` (#453) is skipped with a note (`retired_note`): its assembly stays a plain one; the elements are kept, not rebuilt); `_read_scanners`
  switches a pre-#487 file's object points, phantom, light guide or extra wavelengths in front of
  a scanner to beams of the first wavelength (with a note; `tests/data/before_487`), then refuses
  fields that are not the scan (`scanners.make_scan_fields`). ZMX: `c.zmx_scanner` (#387). Element types include `black_box` (by part number, rebuilt from `l.whitebox`, #266;
  `flipped`, #299; an `objective` element (#355): `front_z_mm` and an `objective` dict of the datasheet values, `field_limit` typed `FrontAperture` or `FieldFalloff`, `flipped` only where true (#648); no format bump, not in the added-keys tables) and `aberrated_paraxial` (a paraxial lens with `aberrations`
  {`ABERRATION_KEYS`: full field, W terms in um}, #323; ZMX export writes it as a plain paraxial
  lens and `c.zmx_left_out` says so), and `cube_section` (#450: a cage cube's section,
  `CUBE_SECTION_KEYS`, checked against its packaged part by `cage_cubes.section_problem`; no format
  bump). ZMX export writes each opening as the largest round aperture inside it (`cage_cubes.with_round_openings`, #471); STEP leaves cube bodies out.
- `c.project_elements` (split from `project_file`, #389): the element types' file keys (`*_KEYS`,
  `ADDED_*_KEYS`, `ABERRATION_KEYS`, `OBJECTIVE_*`, `FOLD_MIRROR_KEYS`, `MIRROR_SCAN_KEYS`, ...) and
  `element_to_dict`/`element_from_dict` (+ `_lens_from_dict`, `_surface_from_dict`, ...; `c.user_parts`
  imports the two). `c.project_fields`: `FIELD_KEYS`, `ADDED_FIELD_KEYS`, `field_to_dict`/
  `field_from_dict`, the light guide (`light_guide_to_dict`, `read_light_guide`, `_read_light_before`,
  `LIGHT_*_KEYS`). `c.project_values`: `ProjectFileError` and the value checks (`check_keys`,
  `read_number`, `read_text`, ...). `project_file` keeps the header, `DESIGN_KEYS`, save/load, the
  design, detector, scanners, stop/lock/assembly checks and the imported source, and
  re-exports the public names (`element_*`, `ProjectFileError`); the new modules never import it.
- `c.zmx_import`: `load_zmx` -> `ZmxImport` (OS + notes): reading the file, then the bench.
- `c.zmx_system_lines` (review of #589): system lines OL's reader misses. `UNIT` other than MM is
  refused (`refuse_other_units`, first thing in `load_zmx`); `system_notes` warns of a paraxial
  working F/# (`FNUM v 1`) and a telecentric object space (`FTYP`), both for a finite object only.
- `c.zmx_configurations` (#524): the multi-configuration editor (`read_configurations` ->
  `ZmxConfigurations`: count, active, `ConfigurationRow`s; `configuration_rows`, the tuples
  `zmx_galvo` and `zmx_scanner` read a scan from). `with_configuration` (first thing `load_zmx`
  does): the active one (default) leaves the text as it is; another gets its THIC CRVT CONN GLSS
  MIND MABB SDIA PRAM APER XFIE YFIE WAVE values written into the text and `MNUM` naming it;
  other operands that differ are named in a note. Pickups: PZUP (`zmx_thickness_solves.with_thickness`)
  and PPAR follow, and (#585, `_follow_surface_pickups`) a curvature, conic, glass or semi-diameter
  picked up from a changed surface, chains too; only if the saved values obey the pickup as it is read
  (scale, column 0), else a "The result may be wrong" note names it (as it does a PZUP or PPAR of
  another column). `is_scan` (only PRAM tilts of breaks beside a mirror): imported whole
  as a scan, another configuration refused; `can_choose` tells the GUI
  (`g.zmx_configuration_dialog`) to ask. The choice is `ImportedSource.configuration`
  (None for the saved one; the project file key is written only when set, for 0.1.7, and is in
  `ADDED_SOURCE_KEYS`), which `zmx_reimport` passes back.
- `c.zmx_import_grouping` (split from `zmx_import`, #555): `lenses_from_surfaces` groups the
  surfaces into lenses (catalogue, window, imported, paraxial), curved mirrors, `MediumFace`s and air apertures.
  A flat face where a medium ends in air is a `MediumFace` of air (not that of beams from infinity in
  front of the SP: `object_medium`'s note); a curved one with no lens is refused.
  OL reads the UNFOLDED text (`_read_optic`, a temporary UTF-16 file, the text as
  `c.zmx_optiland_text.for_optiland` makes it; then each surface gets RC's material of its glass
  and the rays are aimed paraxially, RC aiming them itself), so `read_surface_extras` and every
  surface index are the unfolded text's; messages to the user use the file's numbers
  (`file_numbers`). `ImportedSource` keeps the original bytes. `c.zmx_errors.decode_zmx` /
  `read_zmx_text`: a file's text, UTF-16 (BOM; OL's writer from 0.7.0, OpticStudio) or UTF-8.
  Lines always end in `\n` (OL on Windows and Zemax write `\r\n`; a `\r` hid lines from whole-line edits,
  #584); Save ZMX writes `\n` on every system.
  `without_air_pickups`: drops `GLAS ___BLANK 2 <surface> 1.5 40`, a material picked up from air (#585).
- `c.zmx_optiland_text` (OL workaround, 0.7.0; `optiland_fix.md`): the text OL reads
  (`for_optiland`): `with_glass_numbers` (each GLAS line of a glass RC has gets RC's n_d and V_d:
  OL's database lacks SILICA, BD2, K50, ...; a glass whose data miss the visible gets its index
  at the first of 1-10 um and V_d 0; also used by `prescription_from_zmx_text`),
  `without_pickups` (the file's solved values; unfolding renumbers surfaces),
  `without_fixed_semi_diameters` (RC decides floating apertures, #223); `raycrafter_glasses`
  (RC's material per SURF place, a model glass via `optic_builder.glass`).
- `c.zmx_import_catalogue` (split from `zmx_import`, #380): glasses (`material_name`: air, own
  material, model glass, or a catalogue glass via `read_catalogues`/`catalogue_glass_name`, #213,
  #358) and catalogue lens matching (`match_catalogue`: curvature key, then prescription and
  apertures, either orientation; a rectangular lens by its rectangle instead of its apertures,
  turned as in the file, #476; tolerances `RADIUS_TOLERANCE` etc.). Coated variants share a
  prescription: the part a surface's COMM names is tried first (#508; `zmx_export.name_parts` writes
  the part number on a vendor lens's front surface, as vendors' files do), else the first match.
  `name_catalogue_mirror` (#497, #534): a curved mirror, off axis or on, is tagged `oap_part` only if
  the comment of its surface or of the one in front names a part of its shape and size; written as
  "label - part number" (`zmx_fold_export.part_comment`).
- `c.zmx_import_surfaces`: what RC reads from the text itself (COMM, which OL drops; SQAP and DIAM
  with the fixed flag and decentre, which OL 0.7.0 reads but RC needs more of; see `optiland_fix.md`): `SurfaceExtras`, `read_surface_extras`; the shared records `ClearAperture`, `MediumFace`,
  `AirAperture`, `SurfaceGrouping`; `FIRST_SURFACE_Z`, `first_surface_z` (surface 1's z: further on
  when a finite object would be in front of the axis start), `surface_z_values`; per surface:
  `surface_shape`, `clear_aperture`, `floating_aperture`, `image_surface_aperture`,
  `take_face_obscuration`; `marked_source_plane` (the surface whose COMM has
  `SOURCE_PLANE_MARKER`, #548: only RC's own files; used where `zmx_import_stop.used_source_plane_mark` says).
- `c.zmx_import_lenses`: `imported_lens` (unmatched glass lens: each surface keeps the file's
  aperture as `semi_aperture_mm`, the lens size is the widest, notes on annular/off-centre/obscured),
  `paraxial_lens_from_file`, `drawn_semi_aperture`. A SQAP on any face makes a rectangular lens
  (`file_rectangle`, #416: the rectangle inside all its faces' ones, centred, read in the lens's
  own axes; notes on faces with another rectangle, a round aperture or none, and on OBDC; matched
  to a catalogue part by its rectangle, #476, or a window if both faces have the same one, #23). A paraxial lens: the circle inside it.
- `c.zmx_import_media`: which medium a file's glass becomes on import: the object's
  (`object_medium`, then `source_medium_kept`) and a gap's (`medium_if_one`);
  `source_plane_off_medium_change` (#552: a beam SP on a face that becomes an element and ends
  the medium goes `SOURCE_PLANE_NUDGE_MM`, 1e-6 mm, in front of it, so the face is behind the SP
  and holds the medium after it; an aperture on the SP is in front of it on the bench;
  `nudge_note` only if that face became an element), `last_medium_change_z`;
  `curved_front_thickness_mm` (below, #200).
- `c.zmx_media`: media and windows in ZMX both ways (#189): `named_model_glasses`, `model_glass_for` / `model_glass_miss` (media of our own
  data and DIAMOND, BOROFLOAT33 written as `___BLANK` from their d-line n and V), `window_catalogues`,
  `uses_named_medium` / `has_coated_window` / `has_coated_lens` (for `left_out_of_zmx`); reading: `medium_for_glass`,
  `aperture_for_face` (round or rectangular, #23), `window_from_plate` (round or rectangular; the
  rectangle must be on both faces). Its docstring says what a medium becomes.
- `c.zmx_glass_range`: `zemax_range_um` / `refused_wavelengths_um`: where Zemax traces a catalogue glass (it stops at a
  wavelength outside the formula's limits; OL carries the formula on). Zemax's own limits where OL's data have others
  (most Ohara glasses, LF7): `material_data/zemax_glass_ranges.json`, made by `scripts/make_zemax_glass_ranges.py`. A
  glass refused at any of the design's wavelengths (`zmx_media.written_as_index`) is written as a model glass
  (`index_fit_for`), marked with `MATERIAL_MARKER` and read back by name (`marked_material`), as water is;
  `glasses_written_as_index` tells the user (`left_out_of_zmx`). The fit need not be like the glass from F to C (unlike
  `model_glass_for`): within 1e-6 at up to three wavelengths, 1e-5 to 3e-4 for more (the miss is said). A
  glass within its limits is written by name, byte for byte as before.
- `c.zmx_import_apertures`: `RayExtent`, `traced_ray_extent` (also finds where the rays meet
  each fold mirror), `with_galvo_beams` (#214: the galvo's beams traced from the mirror at rest,
  in their true directions, and merged in; `RayExtent.radius_by_galvo_tilt`), the notes on surfaces that block more than Zemax (per surface), `apertures_from_air`
  (air apertures -> `PlacedAperture`s, or a note why not; with beams, those at/in front of the SP
  and behind its last change of medium, `keep_in_front_from_z` = `zmx_import_media.last_medium_change_z`,
  are kept there, where the bench clips the rays carried back, as Zemax does from the object, #552;
  not for object points, a galvo or scanners), `narrow_beams_to_front_aperture`
  (#207: a round centred aperture at/in front of the SP, narrower than collimated on-axis
  beams, sets their width), `elements_for_media` (a `MediumFace`
  -> an aperture holding the medium, or an obstruction holding it if the face has an
  obscuration, #374; one at/in front of the SP is kept only if it holds `in_front_medium`, the
  beams' source medium, behind `keep_in_front_from_z`, #552) and `make_room_for_image`. `zmx_import` gives every aperture in
  front of the SP `medium_after` = the source medium.
- `c.zmx_import_fields.apply_apodization`: `GFAC G 1` -> Gaussian beams, fill factor
  1/sqrt(G), times h/R where the pupil h is wider than the filled stop's rim R; a note where it cannot be held (not Gaussian, object points, edge not the pupil).
- `c.zmx_import_stop`: the stop (`mark_stop`, `stop_in_air`, `settle_stop_in_air`, `ray_aiming_kind`).
- `c.zmx_import_fields`: aiming (`aiming_notes`) and fields
  (`fields_from_optic` -> `ImportedFields`, field angles). Beams only: collimated, or converging
  to a virtual object (negative object distance).
- `c.zmx_import_object`: a real finite object -> `ObjectPoint`s (`object_points_from_optic`,
  `has_finite_object`): SP at the object, gap unlocked; heights = where OL's chief ray of each
  field starts on the object; NA = sin of OL's on-axis marginal ray (OL workaround #557: iterative aiming at a floating
  stop's DIAM, not its CLAP, `_aimed_at_floating_stop_semi_diameter`; paraxial-aimed, or iterative
  = real aiming at the stop edge where the file's RAIM is real, else fallback + note: #311); the
  object's medium is surface 0's glass (`c.zmx_import_media.object_medium`). Notes: chief ray misses the first lens centre (not
  for a stop in front that the file floats or gives ENPD: an aperture the flds fill, #547, #554). Its
  rays go to the entrance pupil (first lens front) as Zemax's, so an off-axis marginal ray equals
  OL's (#220); the export (Object Space NA) is unchanged.
- `c.zmx_curved_mirror` (#380): a bare MIRROR (no breaks) with CURV != 0, STANDARD, no SCBD,
  (`check_curved_mirror`, called by `zmx_unfold._curved_mirror`; else refused) stays in the
  unfolded text as the surface the light meets (its GLAS that of the surface in front, turned back after an odd number
  of mirrors; the path behind it unfolded as after a fold) -> `UnfoldedZmx.curved_mirrors`
  (`ZmxCurvedMirror`). `give_power` gives OL's surface `mirror_optiland`'s model right after
  reading (so every trace of the import is the bench's); `zmx_import_grouping.lenses_from_surfaces` ->
  `add_curved_mirror` (round `PlacedMirror`, radius = -OL radius, conic, COMM label; size from the
  file's aperture, else `size_curved_mirrors`: max(DIAM, rays x 1.05), note) into
  `SurfaceGrouping.curved_mirrors`. A stop on it makes it the stop (`mark_stop`); the beam is
  described at the first lens or curved mirror (`SurfaceGrouping.first_element`). Tilted (between
  breaks) or off axis: refused by `zmx_unfold._check_mirror`, except an off-axis parabola:
- `c.zmx_off_axis_mirror` (#376): an OAP in a file. Read (`is_off_axis_group`,
  `read_off_axis_mirror`, from `zmx_unfold._off_axis_mirror`): a CONI -1 MIRROR decentred by its
  SCBD (mode 1, Thorlabs; mode 2 behind it takes it back, Edmund, #533) or a COORDBRK in front, then a COORDBRK; follows Zemax's axes (`_Axes`),
  finds P on the path's axis, needs light along the parent axis or from its focus and the last break
  onto the reflected path; kept as a flat surface at P (`ZmxCurvedMirror.off_axis`; `give_power`
  gives it the OAP). Size from CLAP + OBDC at P, else from the rays. A stop on it with aiming
  not real: beams pivot at Zemax's paraxial pupil, the mirror surface's own plane
  (`zmx_curved_mirror.pivot_at_zemax_pupil`, note); Thorlabs MPD129/MPD269 then give Zemax's
  1-degree spots. With RAIM real (a vendor-style stop on the mirror, no disc), Zemax aims at the
  parent's vertex, off the mirror (#463, Zemax-checked): not copied; beams pivot on the mirror, with
  a note (`zmx_import_fields.aiming_notes`). Write (`off_axis_blocks`, from `zmx_fold_export.insert_folds`): COORDBRK to the
  vertex, MIRROR (CURV, CONI -1, CLAP + OBDC at P), COORDBRK onto the path (a collimating OAP behind an odd
  number of mirrors with the parent's axes turned 180 deg about x, CURV > 0: #367, log); a stop on it
  (`WrittenStop`, `zmx_fold_export._written_stop`) is a flat STOP surface at P in front (DIAM fixed:
  the disc the flds fill, `c.off_axis_parabola.stop_radius_mm` times `stop_fill_fraction` (#557), else the mirror's), read back onto the
  mirror (`kept_lines`, keeping the disc's DIAM in `ZmxOffAxisMirror.stop_disc_radius_mm`; a backward
  DISZ to it, a collimating OAP's, is taken by `_off_axis_mirror`; with real aiming the import fills
  the stop, `zmx_curved_mirror.stop_disc`, fraction = DIAM / RC's disc, object pts' NA the cone
  filling the disc, `cones_through_disc`: OL's paraxial aim at the decentred stop is wrong), or,
  where the beams pivot in the parent's vertex plane (`stop_on_the_face` of the whole bench: not
  filled, a focusing OAP as element 0, all flds beams pivoting at `vertex_plane_z`), STOP on the MIRROR
  itself, as Thorlabs' files, so Zemax's paraxial pupil (aiming off) is that pivot (#406; `save_zmx`
  passes it as `stop_on_mirror` to `zmx_export.source_plane_stop_gap_mm`, which then gives None). `zmx_export._plain_off_axis_mirrors` gives OL's writer a plane there.
  Turn 0/90/180/270 only. Fold mirrors in the gap behind it split the distance after its last
  break, as behind any surface (`_folds`; #367's second scanner). OL 0.6.3 puts the pupil of a stop
  on the decentred MIRROR at its decentre, so it cannot trace such a file natively.
- `c.zmx_folds`: the folds as bench elements: `mirror_faces` (z, face axes), `placed_mirrors`
  (outline from the file, else round and sized to the file's rays, `radius_on_face`),
  `in_path_order`.
- `c.zmx_unfold`: also drops surfaces Zemax ignores (the sixth number of a HIDE line, #182).
  A non-zero SCBD is refused, in straight files by `refuse_surface_tilts` (#163), except a
  flat plate tilted and tilted back (`zmx_plate`, #206: `UnfoldedZmx.plates`, or returned with
  the text without the plates' tilt lines, as OL reads SCBD from 0.7.0).
  `unfold_zmx_text` -> `UnfoldedZmx` (text, `ZmxFold` list, file surface
  numbers); `needs_unfolding`; re-exports `ZmxImportError` (defined in `c.zmx_errors` with
  `number_from_file`); a fold mirror's outline from its aperture lines is `c.zmx_fold_outline.read_outline`
  and its incidence and turn from the break's tilt `c.zmx_fold_angles.incidence_and_turn` (both
  split off to keep `zmx_unfold` under 1000 lines). A bare flat MIRROR surface (no breaks; also
  break(0)/MIRROR/break(0)) is a `ZmxFold` of incidence 0 (`_flat_mirror_at_normal_incidence`,
  `zmx_curved_mirror.is_flat_mirror`, #421); export writes it as that one surface (`zmx_fold_export._folds`). A stop on a fold mirror is refused unless
  its place moves no ray (`_stop_position_is_free`: ENPD, object at infinity, XFLN/YFLN all 0,
  RAIM word 2 is 0; #205): then the STOP goes to the first surface after the object and the
  fold's `notes` say so. Text in, text out, no OL, no Qt. The
  conventions (tilt -> incidence and turn, also after a fold; thickness and curvature turned
  back after an odd number of mirrors) are in its module docstring.

- RAIM (word 2: 0 off, 1 paraxial, 2 real; `ray_aiming_kind`) decides an interior stop (behind the
  front surface of the first lens): real -> filled (`fields_fill_stop`), as Optiland real aiming
  (#204, <0.01%). Off, paraxial or no RAIM line, object at infinity, not folded
  (`launches_at_paraxial_pupil`; a file with only ignored surfaces, no fold or galvo, counts as
  not folded, #212): not filled; each beam is the file's paraxial entrance pupil
  (`optic.paraxial.EPD()`, also for F/#, NA and FLOA) and `offset_mm` = -(z_EP - source_z) tan(angle),
  z_EP = surface 1's z + `EPL`; round in the source plane. A stop in air the file gives no aperture
  blocks nothing then and is not made an element. Paraxial aiming is approximated by the same.
  Finite/virtual object or a fold: still filled, with a note (`ObjectPoint` cannot aim at a pupil).
  `aiming_notes` says what was done. Stop at/in front of the first lens: the file's pupil as is
  (but see `filled_front_stop_radius_mm`, #550, #556, #572, and a stop behind RC's marked source plane, #555).
  A filled stop whose rim R is wider than the pupil h (on-axis real marginal ray's height; a floating
  stop's DIAM, whatever its CLAP, #557: `marginal_ray_radius_at_stop_mm`) gets
  `stop_fill_fraction` = h/R (`set_fill_fraction_to_the_pupil`, min 0.05, a note); h >= R: 1 and the
  rim note. Galvo: not filled, silent. Zemax's vignetting factors (VDXN..VANN per field) are
  read for beams (`file_vignetting_factors` -> `BeamField.vignetting`, by the file field at each
  angle pair; wavelength-only fields take the on-axis ones; #222) and noted
  (`vignetting_factor_notes`: applied, or left out for object points / a galvo's beams); each
  aimed beam also gets `BeamField.pivot_z_mm` (the paraxial entrance pupil, #224). Export writes
  them back (`write_vignetting_factors`; unchanged while no beam has any, `exported_tilts`
  makes the field order) and `RAIM` (`zmx_export.
  set_ray_aiming`): `0 2 ...` (real) when `fields_fill_stop`, else `0 0 ...`, so a save reloads alike.
- `c.zmx_plate` (#206, #151, #425): `read_tilted_plate` (the exact SCBD pattern: front `SCBD 1 0 0 dx dy tx ty tz`
  tilting about x or y, back `SCBD 2 0 0 0 0 -tx -ty 0`; flat; air or a medium on either side, #525: refused by `tilt_imported_plates` if the grouping makes the plate part of a lens), `read_break_plate` (the same
  plate tilted by a COORDBRK, the two faces, a COORDBRK tilting back; called by the unfolder before a break
  is read as a fold, `_Unfolder._take_break_plate`; `ZmxTiltedPlate.tilted_by`; the break behind may
  also decentre the axis back onto the one in front, as our export writes it: `recentred`,
  `along_axis_mm`), `tilt_imported_plates` (run by `zmx_import._tilt_plates` once the bench exists:
  tilts each plate, `c.plate_tilt`; moves it back so that its faces, turned about its centre, lie in the
  file's planes, and the elements behind up by `t - through_mm`; refused as `tilt_problem` refuses), the
  note (`plate_shift_mm`, `shift_left_over_mm`: where the file's own axis went, 0 when recentred; a
  decentre is left out). `astigmatism_waves` is the third-order formula the tests check tracing by.
- `c.zmx_return_tilt` (#588): a flat mirror at incidence 0 with a `tilt_deg`: break(a, b) / MIRROR /
  break(-a, -b, order flag 1), the second undoing the first (a fold's two are equal), any direction.
  Angles both ways, and `read_tilted_mirror` (what counts as one; up to 5 deg). `zmx_fold_export._folds`
  writes it, `zmx_unfold._tilted_flat_mirror` reads it. Project file: `tilt_deg` of a mirror, written only if not 0.
- `c.zmx_cube` (#592): a cube that turns the light is front face / break 45 / MIRROR in the glass / break 45 / back face.
  `with_diagonals` (first thing in `save_zmx`, after `check_foldable`) gives the bench with each diagonal as a fold mirror behind
  its cube in `elements`, its z in the middle of the glass, so signs, `signs_matter` and mirror counts are any fold's;
  `is_diagonal` is what `insert_folds` lets stand in glass. Import: `cubes_from_folds` (before `refuse_folds_in_glass`) makes a
  cube of a flat square block of cube glass with a full 45-degree diagonal in its middle whose comment is `DIAGONAL_COMMENT` (a mirrored
  right-angle prism has the same surfaces), `turned_share` 1, with a note; any other mirror in glass is refused. A straight pass is a square window, both ways. An imported return pass has each part twice in one place:
  `arm_clashes` leaves such pairs out, if they are also alike (faces and glass).
- `c.zmx_plate_export` (#425): the file is written with the plates untilted (`untilted_plates`), each
  front face marked (`mark_plates`, `MARKER`); after `insert_folds`, `write_plate_tilts` puts a
  COORDBRK of the tilt in front (thickness 0, the surface in front shortened so the front vertex is where
  the bench's front face crosses the axis), the back face's thickness 0, and a COORDBRK behind that
  decentres back onto the axis then tilts back (`recentring_decentre_mm`) and carries the distance on.
  Behind an odd number of mirrors the tilts and thicknesses change sign. Plates tilt about one axis only.
  A source on a tilted first plate gets a stop surface of its own (`source_plane_stop_gap_mm`): the plate's face is elsewhere.
- `c.zmx_out_of_order` (#151): a flat dummy surface in air that the file reaches by a step backwards
  (or that steps back itself) is left out, its distances merged into its neighbour's (`is_dummy_in_air`,
  `left_out_note`; the walk is `_Unfolder._keep`, `UnfoldedZmx.out_of_order_notes`). Unfolded files only.
  Also the first dummy of light from infinity when it is behind an OAP's P (`_leave_out_dummy_behind_oap`, #533).
- `c.zmx_galvo` (#168): a scanning mirror (galvo) inside a fold, first in collimated light,
  as fields. `zmx_unfold` finds it (`ZmxGalvo`: an inner break pair round the fold's mirror;
  an untilted pair is recorded but never refused) and keeps the mirror at rest; one galvo
  only, first mirror, object at infinity, nothing in front, one on-axis field, an entrance
  pupil diameter (FLOA would aim the beams through the stop), else `ZmxImportError`; stop
  filling is off. Configuration rows end at the first line that is not one; a non-numeric
  value counts as a change. `read_galvo_scan` takes its angles from the configurations (`PRAM` of its
  break, return break following by `PPAR` x -1 or its own rows; else only the saved angle,
  noted); `beam_direction` (two reflections: rest mirror after turned mirror), `galvo_beams`
  (each beam's angle in y and in x, from its true direction, #210), `galvo_fields` (beams with
  `angle_x_deg`, offset at SP in y and x to pivot on the mirror's centre; SP on the file's surface
  in front, gap unlocked; saved angle selected; each beam `round_across_beam`, #208). Notes:
  clipping at rest; MTF-type results approximate if something after the mirror is not round. The
  rim notes (`note_lenses_that_block_more_than_zemax`) and fold sizes also see the galvo's beams
  (`GalvoBeams.directions`, `with_galvo_beams`, #214); a note says at which mirror tilts. FLAP
  counts as a file aperture (Zemax clips at it too), so TWINKLE's tube lens gets no note. `PRAM`/`PPAR` word order inferred
  (TWINKLE files have surface = parameter = 3), so both numbers must match.
- `c.zmx_scanner` (#387): scanning mirrors part way along the path both ways. Export
  (`write_scanners`, after `zmx_fold_export.insert_folds`): the fold's breaks keep the mirror at rest;
  inside them `[pivot break, DISZ p]`, the scanner's break (tilt `galvo_tilt_deg` = sign(fold tilt) x
  angle/2 about the fold's own axis, DISZ -p, COMM `SCANNER_MARKER` + the mirror's name, "(fast axis)" after the design's fast scanner; import reads only the marker and makes its own automatic choice, no override), MIRROR, `[pivot break, DISZ p]`,
  return break (-g, DISZ -p); p = +depth before an even number of mirrors, -depth after an odd one.
  `MNUM` = `scanners.scan_points` (active: nearest rest), `PRAM` rows for both breaks. Import:
  `zmx_unfold._fold` calls `read_scanner` (marked, or with pivot breaks, or a turned mirror anywhere but
  where `zmx_galvo` may take it as beams; must turn about the fold's own axis: a TWINKLE-kind galvo turns
  across it and is refused part way along) -> `UnfoldedZmx.scanners`; `zmx_import` calls
  `apply_scanners` (configurations -> `MirrorScan`s and `ScanPattern`, `sync_fields`; uneven angles,
  other operands, a pattern not ours, a fixed extra tilt with no configurations: `ZmxImportError`). A
  first galvo (fields) and scanners together: refused (`check_not_with_galvo`). Export tells a fold's
  mirror from a curved one by its curvature (0), not by the break before it. Tests: `test_zmx_scanner` (Optiland's native trace of each configuration against the scanned
  fields, 1e-13 mm; round trips).
- `c.zmx_toroid`: toroidal surfaces in ZMX text, both ways (RC's own; was an OL 0.6.3 workaround):
  the IMG (`take_out_image_toroid` before OL reads, `write_image_toroid` over what OL wrote); a
  cylindrical lens surface's `TOROIDAL` lines (`LensToroid`, `write_lens_toroids`, #365), and on
  import every toroidal lens surface made a `STANDARD`/`EVENASPH` of its curve before OL reads
  (`take_out_lens_toroids`, #403; curved in both sections: refused).
- `c.zmx_cylinders` (#365, #403): export of cylindrical and rectangular lenses, and rectangular windows and apertures (#23) (lenses at 0/90 deg):
  `TOROIDAL`, radii swapped at 90 deg, no coordinate breaks (`take_out_turns` zeroes every lens
  face's `rz`), `write_rectangles` (`SQAP`; `c.optic_apertures.take_off_own_outlines` keeps them from OL's writer, #543); an acylinder at 90 deg, or a shaped lens turned other than 0/90, is refused (`check_writable`:
  TOROIDAL has no x-z conic or terms). Import: `zmx_import_grouping.lenses_from_surfaces` marks the
  toroids' faces `is_cylinder`, skips the catalogue for that lens, turns it by `cylinder_turn_deg`
  (power in y and x in one lens, or a toroid that is no lens face: `ZmxImportError`); a `SQAP`
  becomes `rectangle_mm` (`zmx_import_lenses.file_rectangle`, #416). Project file: surface key `cylinder`
  (`ADDED_SURFACE_KEYS`), glass lens keys `rotation_deg` (0/90, else `ProjectFileError`),
  `rectangle_mm` (`ADDED_GLASS_LENS_KEYS`).
- A model glass (`GLAS ___BLANK`) is read from the file text and named by its numbers, dPgF
  included (optics.md 261202, 261204); export writes it back (`write_model_glasses`). Built-in
  media and window materials (water, diamond, oils, Borofloat) are written as a model glass
  fitted to their index at the design's wavelengths (`zmx_media.model_glass_for`, #241; within 1e-6 of
  the index at up to three wavelengths: a first fit, refitted with more weight on them only if it
  misses, #569, files log 261224), and the surface's COMM names the material (`MATERIAL_MARKER`) so import reads it back by name
  (`SurfaceExtras.named_material`); files with no marker match nd and Vd as before.
- Fields given as image heights become angles (`c.zmx_import_fields._field_angles_deg`, OL's chief rays,
  which go through the paraxial pupil's centre). Real image heights with the fields filling a stop (real
  aiming): `refine_image_height_angles` solves each angle again (secant, RayCrafter's own chief ray, through
  the stop's centre) until it lands on the height, as Zemax's does (#204); a note gives the new angles. Aiming
  off/paraxial: OL's angle already does, left alone.
- Media (#189, #181, #200): in `lenses_from_surfaces` a glass `zmx_media.medium_for_glass` accepts (model
  glass, water, catalogue glass) is a medium (`medium_if_one`: the surface's COMM carries `MEDIUM_MARKER`, or no
  marker and it is water / a built-in's numbers followed by glass / runs to the image; any other
  model glass followed by glass is a lens layer; behind a paraxial surface and surface 0 always): behind a
  lens's or window's back surface -> its `medium_after`; after a flat surface with no lens -> a
  `MediumFace` -> an aperture holding it; an object's -> `object_medium`, at infinity too (#489:
  beam angles are in the source medium, as Zemax's are in object space; `_medium_at_infinity`:
  air + note if the glass is no medium or unreadable, or the medium ends before the source plane
  (the stop if in front of the first element, else that element, or the surface marked as the
  source plane in front of them, `used_source_plane_mark`, #548, #555; flat faces in front of it are
  left out, unless they hold the source medium, #552); behind the source plane it may end at a face that became an element, e.g. a cage
  cube's entry face (#545) or a stop in front of the first lens (#555), which `source_medium_kept` checks once the elements are made, else
  air + note). So an image in a model
  glass from a flat face or after a lens is an image in a medium (`focusing.real_focus_z` works).
  A catalogue glass is a medium by its name, as a model glass is (#200: `materials.check_medium`).
  Glass up to the image behind a curved surface with no lens of its own: a thin lens of that
  glass holds the curve (flat back, `curved_front_thickness_mm`) with the same glass as its
  `medium_after`, so the back bends nothing (a note). A flat plate of a window material (equal round apertures)
  is a window (`zmx_media.window_from_plate`).
- Export of media: each gap's medium is the glass of the surface in front of it, written as
  `___BLANK` (n_d, V_d), or a catalogue glass by name with its catalogue in `GCAT`
  (`zmx_export._catalogues_of`), and that surface gets the comment `MEDIUM_MARKER` (`zmx_export.mark_media`,
  surfaces from `zmx_media.medium_surface_numbers`; an existing COMM keeps its text, marker
  appended; `SurfaceExtras.marks_medium` reads it back); the image surface's glass line is taken out (`take_out_image_glass`); a
  mirror in a medium (#201): see `c.zmx_fold_export` below; `left_out_of_zmx` says the
  dispersion is estimated and that coatings (windows', and those given to lenses, #316) are not kept.
- `c.zmx_import_stop.mark_stop`: a file's stop on a lens surface makes that lens the stop; the flds fill
  it if the file's aiming is real (see RAIM) unless it is the first lens's front; there only with real aiming and
  FLOA, or (#572, evaluation #235: US02158507-1, also with its object at 300 mm) a curved front, an ENPD or F/# and an
  object at any distance (a virtual one too, not run in Zemax) or an object-space NA (evaluation
  front_stop_curved_object_na; not with the object at infinity: no cone), filled to the real on-axis marginal height (`marginal_ray_radius_at_stop_mm`, not the paraxial one); never an off-axis
  mirror (#463: `_real_aiming_fills_curved_front`, explicit, its real height 12.716 mm only just passes its 12.7 mm
  rim), a flat front (the vertex plane is the stop; a flat-based asphere is curved), a pupil under
  `STOP_FILL_RANGE`'s least fraction (it would be widened);
  not filled and curved: `aiming_notes` says the beams go over the vertex plane
  (`filled_front_stop_radius_mm`, object points #550, beams #556: as Save ZMX writes it; aimed at the
  curved face, not its vertex plane, as Optiland does; filled to the file's stop size, a fraction of a wider
  rim via `set_fill_fraction_to_the_pupil`; the stop size is its DIAM whatever its CLAP, as Zemax fills
  (#557, Zemax-checked: the evaluation's probes floating_stop_diam5_clap12p7 and
  floating_stop_diam12p7_clap5, copied to tests/data/zemax); a DIAM
  wider than the rim (a smaller CLAP): unfilled, object points' cone reaching the DIAM, the rim blocking the rest). `stop_in_air` / `settle_stop_in_air`: a stop in air
  behind the first lens (with a finite object and FLOA or ENPD (#554: Save ZMX's stop at a
  diverging beam's SP), also one between the object and the
  first lens's front along the axis, clear of it by `gaps.touching_gap_mm`: its own paraxial
  pupil, filled whatever the aiming, `_filled_stop_in_front`, #547; a floating one with a file aperture is that aperture, filled to its DIAM, #557;
  on a medium face it holds the
  medium; with OBNA etc. it only clips
  the file's cone: a plain aperture; beams' FLOA stop behind RC's marked source plane, in air or holding
  a medium, the same way, and it may touch the lens, #555) becomes a stop aperture (real aiming: the flds fill it), sized (when the file gives none and
  the aperture is not FLOA) twice the on-axis marginal ray's height there, as real aiming
  fills (`marginal_ray_radius_at_stop_mm`), not its drawn DIAM. Other round air
  apertures behind the SP become set apertures, blocking or not (`apertures_from_air`, #22).
  At/in front of the SP such an aperture narrower than the beams narrows them when every
  fld is a collimated on-axis beam (`narrow_beams_to_front_aperture`, run before `galvo_fields`).
  An obscuration on a flat surface in air becomes an obstruction (`c.zmx_obstructions`).
  Left out with a note: at/in front of the SP otherwise (incl. a stop in front, which sets the SP),
  elliptical (`SurfaceExtras.unsupported_aperture`), off-centre (OBDC), size 0,
  two at one z (the larger by area goes; the note says if the smaller is not inside it, `_lies_inside`), or not fitting beside a lens (`gaps.touching_gap_mm`, a
  catalogue lens may be thicker than the file's). SQAP -> `PlacedAperture.rectangle_mm` (#23, in air and on a
  medium face; on a lens face the lens's rectangle, #416; on a stop in air the inscribed circle, noted, as a
  stop is round), CLAP r_min>0 -> outer circle, noted. `zmx_import_surfaces.clear_aperture` reads OBDC beside SQAP as the rectangle's decentre. An aperture on the IMG surface: a round centred one is
  `OS.image_semi_aperture_mm` (`image_surface_semi_aperture`, #225; no element, the focus plane
  stays), any other (SQAP, ring, off centre, obscuration) is left out with a note. Export writes
  CLAP on the last surface (`write_image_aperture`). `make_room_for_image` (any last aperture, stop incl.) keeps the
  image `MIN_IMAGE_GAP_MM` behind it. The IMG surface's own opening is round only.
- `c.zmx_export`: `save_zmx` refuses a bench with a black box (Zemax would need the vendor's
  file; #266). `save_zmx`: the OL system (`c.optic_builder.build_optic_for_beam` /
  `build_optic_for_object`; object pts not filling a stop get it on a curved mirror in front of
  every lens, where they are aimed, `_stop_where_points_aim`, #547: an OAP's is the flat stop at
  P) written by OL, then its text corrected for Zemax
  (`fix_semi_diameters`; `write_filled_part_of_stop`: with `stop_fill_fraction` < 1 the STOP's DIAM is the
  filled radius under the rim's CLAP, which Zemax fills and the import reads back, #557; so is a SQAP stop's at any fraction, as its
  DIAM would be the corner's, #592; `set_glass_catalogues` from the vendors' files and, for lenses with none,
  the catalogue `find_glass` finds each glass in; see `optiland_fix.md`; OL writes a PARAXIAL
  surface's `PARM 2 1` itself from 0.7.0), then `set_gaussian_apodization` (`GFAC 1 1`)
  where `is_gaussian` (not object points), then `set_afocal_image_space` if the output is
  afocal (`c.availability.has_afocal_output`). With beams that fill no stop and a source
  plane in front of the first surface, or on an aperture in front of the lens with OL's stop
  (`c.optic_builder.unfilled_stop_element`; gap 0, e.g. a cube's entry face, #549), or behind
  apertures/obstructions in front of it (negative gap, #553: after their surfaces,
  `zmx_fold_export.surfaces_before_source_plane`, which `_place_surfaces` uses too, `_with_stop_behind`; not with the SP on the front of OL's stop
  lens; a diverging beam's point source behind surface 1 is a virtual object there, #561), the file's
  stop is a new surface at the source plane, in its medium (`source_plane_stop_gap_mm`,
  `put_stop_at_source_plane`). The object's medium is the whole bench's `medium_at_source`
  (`_put_object_in`): in `with_round_openings` a cube's entry face on the source plane is an
  aperture in front of it, in air (#549). Beams that fill a stop behind the
  first lens's (or curved mirror's) front keep it there; a source plane in front of the first surface
  gets a flat surface 1 in the source medium, COMM `SOURCE_PLANE_MARKER` (+ the medium's markers),
  DISZ = gap, the object's finite DISZ less the gap (`source_plane_surface_gap_mm`,
  `put_source_plane_surface`, #548); `fields_from_optic` puts the source plane back on it
  (else at the first lens: a cube's openings and the source medium in front were lost). Also with the
  stop in front of the first lens (#555: else the SP went to the stop, the stop was left out and a source
  medium ending at it lost); the import then makes the stop an aperture the beams fill
  (`used_source_plane_mark`, `_filled_stop_in_front`). Not with the stop on the first lens's front
  (the SP stays at that front, the beams fill the stop there, #556). A source plane on a surface
  in front of the first lens (gap 0, a cube's entry face) gets the marked surface too (#552).
  Beams that all pivot at one
  `pivot_z_mm` off the source plane, or whose offsets have them all cross the axis at one place
  (`_common_pivot_z`), collimated (#433; not the OAP-face case, #406): that surface is
  written even at gap 0 (or on an aperture in front of the source plane), and after the folds and
  spiders (before `write_scanners`) a virtual STOP goes in as surface 1 at the pivot, DISZ = z of
  that written surface - pivot (negative behind it), flat, no
  aperture (`virtual_stop_pivot_z`, `put_stop_at_pivot`): Zemax's paraxial pupil is the pivot
  (nothing in front). `file_pivot_z_mm` returns it. Read back by `c.zmx_virtual_stop`. The system written has no
  fold mirrors (`without_fold_mirrors`); their folds are inserted last (below). Writes to a scratch file
  first, so a refusal leaves no file.
- `c.zmx_export_fields` (#518): the angles, heights and vignetting factors written, each pair once.
  Signs dropped only where the WHOLE bench (folds, plate tilts) is its own mirror image in x / in y
  (`signs_matter`, per axis: tilted plate, fold, scanner, OAP, obstruction off axis, odd spider);
  kept with vignetting factors. Object pts: distance from the axis in y only if
  `is_round_about_axis`, else x and y. A new element that is one-sided goes in `_one_sided`.
- `c.zmx_fold_export`: `insert_folds` puts each fold mirror (COORDBRK, MIRROR, COORDBRK) into
  the text from its path z and the path z of the text's surfaces (so it works with and without
  the stop surface at the source plane; ties in z follow the bench's order). The inverse of
  `c.zmx_unfold`: signs reversed after an odd number of mirrors, tilt from `turn_deg` for the
  file's axes there; turn 0/90/180/270 only, and no offset face or POLYGON outline (#451: Zemax takes a polygon only as a `.uda` user aperture file, which is not written; `check_foldable`, `ValueError`); ELLIPSE_FREE is `ELAP` of its width and length. A curved mirror
  (#380) stays in the system OL writes (`without_fold_mirrors` drops flat ones only), which
  writes it STANDARD (CURV = -1/radius_mm, CONI); `_as_curved_mirror` puts the MIRROR glass
  (for any medium's) and its label, and counts it as a mirror passed (turned back itself after an odd number, then
  what follows reversed). A mirror in a medium (#201) needs nothing more: a
  COORDBRK has no GLAS and stays in the glass of the surface in front, as Zemax's own files have it; the
  surfaces added in front of a mirror (dummy, stop at an OAP) carry the glass and its marks on (`medium_lines`).
  Two media at one mirror (never on a bench) are refused (`media.mirror_problem`). Read back: `zmx_unfold` keeps
  a curved mirror's surface in the glass in front, a fold takes `medium_after` from in front (`load_zmx`);
  a mirror in a lens's glass (a prism) is refused once lenses are known (`zmx_folds.refuse_folds_in_glass`,
  `lenses_from_surfaces`); a galvo in a medium is never read as fields (`galvo_position_problem`). A flat dummy
  surface at the start of the axis goes before a mirror in front of the first surface of an
  infinite object. Only the SURF lines are renumbered: Optiland's text has no other numbered
  reference (STOP is inside its block). Zemax's own folds pick the second break's tilt up from
  the first (a PPAR line, by surface number); we write the same value twice instead.
- `c.zmx_obstructions` (#374, #393): obstructions both ways. Export: `write_obscurations` (in
  `save_zmx`, before the folds) gives each obstruction's surface `OBSC 0 r` / `ELOB` / `SQOB`
  (half-widths) and `OBDC` if off centre, and `SPID width n 0` (Zemax's spider: full width,
  half-lines from the centre, first arm along local +x, no hub; pinned in optiland#1014). One
  aperture per surface: `separate_spiders` (after `insert_folds`, which needs one surface per
  element; before `write_scanners`, which numbers its own) moves a spider beside a body onto a
  new surface right behind it (body DISZ 0) and renumbers; then `turn_spiders` (#418) puts a
  spider whose first vane is off Zemax's arms (`spider_turn_deg`, within half a vane step; the
  default 45 degrees too) between COORDBRKs about z (+t, DISZ 0; spider DISZ 0, OBDC in the
  turned axes; -t, the distance on). Same sense in front of and behind mirrors (local x, y are
  the path's); checked against Optiland's own frames in `test_obstructions`. Import:
  `read_surface_extras` reads them (and `SPID`) into `SurfaceExtras.obscuration`
  (`ZmxObscuration`); a flat surface in air passes it to `AirAperture.obscuration`, and
  `obstructions_from_air` (before `apertures_from_air`) makes a `PlacedObstruction` (a spider:
  vanes at the file's turn, 0 unless turned, no body), joins a spider to a body at the same z and centre, and notes
  each after joining (in a medium both are medium faces: `zmx_import_apertures.elements_for_media`
  joins them the same way, `takes_vanes` / `with_vanes`, #436); kept also in front of the SP (beams are traced back through it; not with a
  finite object). `OBSC` with r_min > 0 (a ring) is left out with a note. On a lens's outer face,
  a paraxial lens or a centred curved mirror (#396, `zmx_import_surfaces.take_face_obscuration` ->
  `SurfaceGrouping.face_obscurations`) it becomes an obstruction at the surface's vertex, in
  front (in the medium of the gap there) or behind a back face in air, path key surface number
  -/+ 0.25; on an inner cemented
  face, behind a lens into a medium or on an off-axis mirror it is only noted. A spider turned by
  a pair of COORDBRKs about z (+t, -t, nothing else turned or moved, a flat surface in air with
  only SPID/OBDC between) is read by `zmx_unfold` (`read_turned_spider`,
  `UnfoldedZmx.spider_turns_deg`) and `read_surface_extras` (`turned_obscuration`: vanes at t,
  centre turned back; joined to a body within `CENTRE_TOLERANCE_MM`); any other break about z
  is still refused.
- An `obstruction` element in a project file: `OBSTRUCTION_KEYS` (shape, sizes, centre, vanes); no
  format bump (a new element type).
- `c.zmx_emitter_points`: `put_object_in_tissue`, a phantom's unscattered rays in the file: the object at the emitter's depth in a model glass of the tissue's index, a flat surface
  at the SP (none where the SP gap has that index), `FTYP`'s telecentric flag for cones about the axis. Opened again: an aperture holding the immersion, no phantom, and the importer's telecentric warning.
- `c.zmx_left_out`: `left_out_of_zmx` (what a design uses that ZMX cannot hold), `left_out_message`;
  labels (not mirrors'), open apertures, locks, tolerances, rays per fld, dropped sides (#518);
  a tilted beam with `round_across_beam` (when it has an effect) is listed (#208); beams pivoting
  (`pivot_z_mm`) off `zmx_export.file_pivot_z_mm` are (#406: only beams pivoting in two places,
  or with a vergence, since #433), offsets only beyond their pivot's.
- `c.zmx_virtual_stop` (#433): `take_out_virtual_stop` (text pass at the start of `load_zmx`: a flat
  plain STOP as surface 1 (Zemax's resave lines allowed, `_PLAIN_LINES`; no fixed aperture), object
  at infinity, negative DISZ -> DISZ 0 and the thickness, so the
  unfolder and the lens grouping see a stop in front of the first lens; the file is then read from the
  text), `pivot_at_virtual_stop` (after the bench is made, not with a galvo or filled stop: each beam's
  `pivot_z_mm` = source z - thickness, offset by `fields.pivoted`, a note; else
  `virtual_stop_not_used`'s note). A positive DISZ is an
  ordinary stop in front: the source plane goes on it (same rays, no `pivot_z_mm`).
- `c.zmx_thickness_solves` (#491): `solve_thicknesses` applies each `MAZH height zone` (marginal ray height
  solve) to the text's DISZ, right after the virtual stop is taken out and before unfolding, so all the
  import reads follows. Traces the straight system (`zmx_import._system_to_solve`; a file with a solve is
  read twice or more): paraxial at zone 0, else a real ray, aimed as RAIM says. Within 1e-6 mm of the file: kept to the
  last digit; > 1e-3 mm: a note. `PZUP` followers move too. Not applied, with a note: next surface not
  traced (a break, a fold mirror), a tilted plate or cylinder in the file, a thickness that would turn negative.
  A mirror in parallel light (vendors' OAPs) is solved from its curvature. Other solves
  (`CHZH`, CURV types but 0, 1, 4): a note only. 490 of 492 readable `MAZH` files in the lens vault and vendors' OAPs give
  Zemax's stored value within 0.01 mm (452 within 1e-6).
- `c.zmx_reimport`: Re-import Original ZMX (#61): `reimport_original_zmx(state, catalog,
  discard_changes)` writes `imported_from`'s bytes under their file name (`original.zmx` if it
  has none) to a temp folder, runs `c.zmx_import.load_zmx`; `ValueError` if not a ZMX import or
  `reimport_would_lose_edits` without `discard_changes`. `why_cannot_reimport`.
  `reimport_would_lose_edits` (#544) counts every edit a re-import replaces (coatings, names,
  detector, tolerances...), unlike `OS.modified_since_import` (optics only, for the title);
  only the selected fld and ray count are left out. `OM.reimport_would_lose_edits` wraps it.
  `OM.reimport_original_zmx` replaces ONLY the bench, as an undo step: project file, named
  designs and `chosen_design` stay, the design is unsaved if it differs from what was saved
  (unlike `OM.load_zmx`). Front ends: `Bench.reimport_original_zmx`, tool of the same name,
  File > Re-import Original ZMX (`g.file_actions.reimport_zmx`; asks only if edits would be lost; redraws
  with `show_new_design`, not as a fresh design). Not done: showing what the importer now does
  differently from `imported_design`.
- `tests/data/zemax`: files Zemax saved; `test_zemax_values` compares RayCrafter's rays with
  the numbers in them.

## Rules and pitfalls
- Reloading an export in OL or RaCr proves little: reader and writer can share a mistake. Only
  Zemax says whether a file is right.
- Exports are UTF-8, which Zemax reads as a single-byte encoding: keep them ASCII (or move to
  UTF-16 with a byte order mark before writing any other text).
- A beam splitter cube (#592) is its own element type, `beam_splitter_cube` (`front_z_mm`, `size_mm`, `material`, `coating`,
  `turn_deg`, `turns`, `turns_back`, and how it shares the light: `ADDED_BEAM_SPLITTER_CUBE_KEYS`), not a window with more keys: 0.1.8 would open such a window and drop the diagonal. It refuses the
  type as made by a later version. ZMX: `c.zmx_cube` above.
- A wave plate or polariser is an element type, `polarisation_plate`, for the same reason. The design key `source_polarisation` is written only for
  polarised light (as `return_passes`), so 0.1.8 opens every other design; `source_power_mw` likewise only when given. ZMX: the plates' glass, with a note (`c.zmx_left_out`).
- `return_passes` (#588, return_pass.md) is written only when the design has one, so that an older
  RaCr opens every other file; it refuses this one as made by a later version.
- File format versions (#341). A new key does not change `FORMAT_VERSION`: add it to
  `ADDED_DESIGN_KEYS` (or a table like it for other objects) with its value when missing, and
  never change that value. Unknown keys, element types and values are still refused, so an
  older RaCr never drops data silently. Write a new key only where it is set, if that is easy, so that
  the last release still opens designs that do not use it (`_rectangle_if_set`, `configuration`). Bump `FORMAT_VERSION` only for a rename, a restructure
  or a changed meaning, at most once per release, with one upgrade step that lasts until the
  next release; re-save every file we hold (this repo, the evaluation, tissue phantom and
  lens vault repos, the project folder's examples) and drop the step after it. Never reset the number to 1.
- Optiland 0.6.3's native trace of a PARAXIAL surface behind an odd number of mirrors sends the
  rays back (evaluation#21; fixed on OL main by optiland#1109, unreleased; `optiland_fix.md`). Our
  files are right: Zemax agrees with RaCr (the evaluation design fold_SMOD45, 4e-15 mm). Tests that trace a folded file
  in OL keep ideal lenses behind an even number of mirrors (`test_zmx_scanner`).
- Fold export is checked two ways, never against its own reader alone: Optiland's surface
  positions and real-ray hits in the written file against the straight system's
  (`test_zmx_fold_export`) and the importer's unfolder. Curved mirrors: OL's reader traces the
  file natively (real reflection, negative thicknesses) to the bench's unfolded image hits, 1e-9
  mm (`test_zmx_curved_mirror`; paraboloid, sphere, Newtonian, Cassegrain). OAPs (#376,
  `test_zmx_off_axis_mirror`): OL's native trace of the written file against the bench, the round
  trip, Thorlabs' MPD129/MPD269 (tests/data/zemax) against Zemax's spots, also after a round trip
  (#406), and a stop the flds fill (OL natively for a focusing OAP). OL 0.6.3's native trace
  of a collimating OAP's file gives NaN (its conic root choice, as in stage 0 of #376), so that
  is checked by the round trip and an independent trace only.
- Imported lens sizes (unmatched lenses, #148): a surface with a file aperture (or a floating one,
  `zmx_import_surfaces.floating_aperture`, #223: a lens face whose DIAM has 1 as its second word and no
  CLAP/FLAP/SQAP; a curved mirror's too, #272, Zemax-checked) has it as its own `semi_aperture_mm`, else None; `PlacedLens.semi_aperture` is the widest: max of the file's
  apertures and the DIAM of surfaces with none (default 12.7 if neither). Never narrower than
  a surface's own, and a surface with none blocks no more than the old min() rule did. A
  catalogue lens keeps its catalogue sizes (`zmx_import_catalogue._same_apertures` compares per surface).
- Outside sizes in files (#145). Project: `project_elements.OUTSIDE_SIZE_KEY` in a lens's `part`, only where its glass is
  larger than what passes light (nearly all Edmund lenses, Thorlabs' molded aspheres and mounted cylinders); 0.1.7 refuses
  the unknown key, 0.1.8 keeps it and writes it back but does not use it. The clear aperture Thorlabs states is never in a file (`c.clear_aperture`). ZMX out:
  `write_outside_sizes` puts the outside size on every glass face as `MEMA <radius> 1` (fixed); a lens of one size keeps
  `MEMA <clear> 0`. ZMX in: MEMA never stops light. A catalogue match has the catalogue's sizes. An unmatched round lens
  takes the largest MEMA marked fixed on its glass faces (`zmx_import_lenses.outside_diameter_mm`) if larger than the
  clear size and its faces reach it (else a note); an unmarked one is ignored, as Zemax works those out itself.
- ZMX import is lossy and reports every simplification as a note; it refuses tilts,
  decentres, mirrors that are not simple folds (COORDBRK, flat MIRROR, COORDBRK with equal tilt
  about x or y only) or on-axis curved mirrors (a bare curved MIRROR, #380) and surfaces other than spheres, conics and even aspheres without an r^2
  term (on a flat base the term is read exactly as a parabola, `prescription.flat_base_as_parabola`). ZMX files carry no detector or back aperture.
- Zemax's local z points AGAINST the light after an odd number of mirrors, and its tilts are
  in that frame: the second fold's turn is not the first's. Never "fix" a sign in
  `c.zmx_unfold` without `test_zmx_unfold`'s check against Optiland's own surface positions
  (`position_in_gcs`), for both axes, both signs and two folds.
- A mirror's outline comes from its SQAP, ELAP, CLAP/FLAP, then DIAM (Zemax does not block at
  DIAM, so the mirror is the larger of it and what the file's rays need); with none, it is
  round and sized to the file's rays. Surface numbers shown to the user are the file's.
- A fold never moves the source plane: beams are defined at the stop or first lens (or RC's
  marked source plane, #548, #555) as ever,
  and mirrors may stand in front of them (`placement.source_plane_problem`). Several
  configurations (MNUM): one is imported, the saved one unless another is chosen
  (`c.zmx_configurations`), with a note, unless they turn a galvo (`zmx_galvo`) or scanners
  (`zmx_scanner`), which take them all.
- The image surface is imported with its shape (`_image_shape`): sphere or toroid (#191), conic
  or even asphere (#195; OL writes these, `EVENASPH`, on export), in any medium or glass (#200).
  Odd terms, or a toroid with a conic constant or polynomial terms: made flat with a note.
- A user part keeps each element's role (`ROLE_KEYS`: `is_stop`, `is_back_aperture`, written
  with `on_bench` False too, #308).
- After Import ZMX the design counts as saved. "Lock focus" is not stored in files.
- Known gaps parked as issues (#10, #11, #12, #24; detector
  not in ZMX #105).

## Log
In `log/files.md`: read it only before changing or reversing a decision; add new entries there.
