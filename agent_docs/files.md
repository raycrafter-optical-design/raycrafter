# files: project files and Zemax ZMX import/export

## Scope
`c.project_file` `c.project_upgrades` `c.zmx_import` `c.zmx_import_surfaces`
`c.zmx_import_apertures` `c.zmx_import_lenses` `c.zmx_import_fields` `c.zmx_import_object`
`c.zmx_media` `c.zmx_errors` `c.zmx_fold_outline` `c.zmx_galvo` `c.zmx_plate` `c.zmx_export` `c.zmx_fold_export`
`c.zmx_toroid` `c.zmx_reimport`; the Bench file methods are
`raycrafter.design_files` (scripting.md); File menu is `g.file_actions`.
Tests: unit `test_project_file` `test_zmx_import` `test_zmx_unfold` `test_zmx_export`
`test_zmx_fold_export` `test_zemax_values` `test_zmx_left_out` `test_zmx_reimport`
`test_zmx_import_apertures` `test_zmx_import_lens_apertures` `test_zmx_import_object`
`test_zmx_media` `test_zmx_galvo` `test_zmx_plate` `test_zmx_twinkle_excitation`; gui `test_files`.

## Map
- `core/default_design.raycrafter` (package data): the design every new `OpticalModel` starts with
  (so `Bench()`, the MCP headless model and a fresh app launch too; one ACT508-200-A, three 25 mm beams,
  image plane in focus). `OM.__init__` reads it with `read_project` (`DEFAULT_DESIGN_FILE`, ~1 ms; format
  upgrades apply): untitled, counts as saved. `OpticalModel(empty=True)`, `Bench(empty=True)`, File > New
  and New from Example are the empty bench / examples. A catalogue without `DEFAULT_LENS_PART` starts
  empty. `MW()` with no model opens it as saved (no autofocus); `MW(model)` autofocuses unless
  `focus_on_start=False`. Tests that need the old single lens at z = 100 use `tests/act508.py`.
- `c.project_file`: `.raycrafter` JSON (`raycrafter-project`, `FORMAT_VERSION`; 33 adds `light_guide`, checked by
  `fields_match_guide`, #330; 34 the detector's `acceptance_na`, null for any angle; 35 its `light_before`, the user's light it keeps aside
  (`_read_light_before`; its `fields_fill_stop` added within 35, missing reads as false); 26 adds the EP:
  `evaluation_plane_separate`, `evaluation_z_mm`, `_read_evaluation_plane`, #245; 28 adds
  element type `black_box`, by part number, rebuilt from `l.whitebox`, #266; 29 adds
  `colour_rule_automatic`, #284: older files open with it False, their rule kept; 30 adds `flipped` to a
  `black_box` element, #299: older files open with it False; user parts v11 likewise; 31 adds
  element type `aberrated_paraxial`, a paraxial lens with `aberrations` {`ABERRATION_KEYS`: full field,
  W terms in um}, #323; user parts v12; 32 adds `tissue_phantom` and `emitter`, null for none / the default, and
  `source_medium_before_phantom`, `c.phantom_settings`, 2p_tissue_phantom #13 (user parts v13: each element's role); a plain paraxial lens is still `paraxial`; ZMX export writes
  it as a plain paraxial lens and `c.zmx_left_out` says so);
  `save_project`/`load_project`, `project_to_dict`/`project_from_dict` (`_design_to_dict`,
  `_design_from_dict`, `DESIGN_KEYS`), `element_to_dict`/`element_from_dict`; old versions
  upgraded step by step (`_upgraded`); `ProjectFileError`. Holds `imported_from` (the
  embedded ZMX + bench as imported). Format 27 (#252) adds `tolerances` (`c.tolerance_set`; by element
  index, as ids are not saved; null in files upgraded from 26 = the defaults).
- `c.project_upgrades`: one step per old format version (`_upgrade_from_version_N` in
  `UPGRADES`), on the raw JSON; `add_missing_surface_keys` (also user parts).
- `c.zmx_import`: `load_zmx` -> `ZmxImport` (OS + notes). Sections: reading the file, lenses,
  catalogue matching. OL reads the UNFOLDED text (`_read_optic_of_text`, a temporary file), so
  `read_surface_extras` and every surface index are the unfolded text's; messages to the user
  use the file's numbers (`file_numbers`). `ImportedSource` keeps the original bytes.
- `c.zmx_import_surfaces`: what OL does not read (OL workaround: SQAP, COMM, non-stop DIAM; see
  `optiland_fix.md`): `SurfaceExtras`, `read_surface_extras`; the shared records `ClearAperture`, `MediumFace`,
  `AirAperture`, `SurfaceGrouping`; `FIRST_SURFACE_Z`, `first_surface_z` (surface 1's z: further on
  when a finite object would be in front of the axis start), `surface_z_values`.
- `c.zmx_import_lenses`: `imported_lens` (unmatched glass lens: each surface keeps the file's
  aperture as `semi_aperture_mm`, the lens size is the widest, notes on annular/off-centre/obscured),
  `paraxial_lens_from_file`, `drawn_semi_aperture`.
- `c.zmx_media`: media and windows in ZMX both ways (#189): `named_model_glasses` (media of our own
  data and DIAMOND, BOROFLOAT33 written as `___BLANK` from their d-line n and V), `window_catalogues`,
  `uses_named_medium` / `has_coated_window` (for `left_out_of_zmx`); reading: `medium_for_glass`,
  `face_semi_diameter_mm`, `window_from_plate`. Its docstring says what a medium becomes.
- `c.zmx_import_apertures`: `RayExtent`, `traced_ray_extent` (also finds where the rays meet
  each fold mirror), `with_galvo_beams` (#214: the galvo's beams traced from the mirror at rest,
  in their true directions, and merged in; `RayExtent.radius_by_galvo_tilt`), the notes on surfaces that block more than Zemax (per surface), `apertures_from_air`
  (air apertures -> `PlacedAperture`s, or a note why not), `narrow_beams_to_front_aperture`
  (#207: a round centred aperture at/in front of the SP, narrower than collimated on-axis
  beams, sets their width), `apertures_for_media` (a `MediumFace`
  -> an aperture holding the medium) and `make_room_for_image`.
- `c.zmx_import_fields.apply_apodization`: `GFAC G 1` -> Gaussian beams, fill factor
  1/sqrt(G); a note where it cannot be held (not Gaussian, object points, edge not the pupil).
- `c.zmx_import_fields`: stop (`mark_stop`, `stop_in_air`, `settle_stop_in_air`, `aiming_notes`) and fields
  (`fields_from_optic` -> `ImportedFields`, field angles). Beams only: collimated, or converging
  to a virtual object (negative object distance).
- `c.zmx_import_object`: a real finite object -> `ObjectPoint`s (`object_points_from_optic`,
  `has_finite_object`): SP at the object, gap unlocked; heights = where OL's chief ray of each
  field starts on the object; NA = sin of OL's on-axis marginal ray (air only; a glass on
  surface 0 is refused, OL ignores it). Notes: chief ray misses the first lens centre. Its
  rays go to the entrance pupil (first lens front) as Zemax's, so an off-axis marginal ray equals
  OL's (#220); the export (Object Space NA) is unchanged.
- `c.zmx_folds`: the folds as bench elements: `mirror_faces` (z, face axes), `placed_mirrors`
  (outline from the file, else round and sized to the file's rays, `radius_on_face`),
  `in_path_order`.
- `c.zmx_unfold`: also drops surfaces Zemax ignores (the sixth number of a HIDE line, #182).
  A non-zero SCBD is refused, in straight files by `refuse_surface_tilts` (#163), except a
  flat plate tilted and tilted back (`zmx_plate`, #206: `UnfoldedZmx.plates`, or returned).
  `unfold_zmx_text` -> `UnfoldedZmx` (text, `ZmxFold` list, file surface
  numbers); `needs_unfolding`; re-exports `ZmxImportError` (defined in `c.zmx_errors` with
  `number_from_file`); a fold mirror's outline from its aperture lines is `c.zmx_fold_outline.read_outline`
  (split off to keep `zmx_unfold` under 1000 lines). A stop on a fold mirror is refused unless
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
  `aiming_notes` says what was done. Stop at/in front of the first lens: the file's pupil as is.
  A filled stop whose rim R is wider than the pupil h (on-axis real marginal ray's height) gets
  `stop_fill_fraction` = h/R (`set_fill_fraction_to_the_pupil`, min 0.05, a note); h >= R: 1 and the
  rim note. Galvo: not filled, silent. Zemax's vignetting factors (VDXN..VANN per field) are
  read for beams (`file_vignetting_factors` -> `BeamField.vignetting`, by the file field at each
  angle pair; wavelength-only fields take the on-axis ones; #222) and noted
  (`vignetting_factor_notes`: applied, or left out for object points / a galvo's beams); each
  aimed beam also gets `BeamField.pivot_z_mm` (the paraxial entrance pupil, #224). Export writes
  them back (`write_vignetting_factors`; unchanged while no beam has any, `exported_tilts`
  makes the field order) and `RAIM` (`zmx_export.
  set_ray_aiming`): `0 2 ...` (real) when `fields_fill_stop`, else `0 0 ...`, so a save reloads alike.
- `c.zmx_plate` (#206): `read_tilted_plate` (the exact SCBD pattern: front `SCBD 1 0 0 dx dy tx ty tz`
  tilting about x or y, back `SCBD 2 0 0 0 0 -tx -ty 0`; flat, glass in air), `plate_problem` (run by
  `zmx_import._check_plates` once the bench exists: traces every field to the plate, the marginal rays'
  angle to the chief ray gives the astigmatism the tilt would add, `astigmatism_waves`; refuses above
  `MAX_ASTIGMATISM_WAVES` = 0.01), the notes (`plate_shift_mm`, `shift_left_over_mm`).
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
- `c.zmx_toroid`: a toroidal IMG in ZMX text, both ways (OL workaround, `optiland_fix.md`):
  `take_out_image_toroid` before OL reads, `write_image_toroid` over what OL wrote.
- A model glass (`GLAS ___BLANK`) is read from the file text and named by its numbers, dPgF
  included (optics.md 261202, 261204); export writes it back (`write_model_glasses`). Built-in
  media and window materials (water, diamond, oils, Borofloat) are written as a model glass
  fitted to their index at the design's wavelengths (`zmx_media.model_glass_for`, #241), and the
  surface's COMM names the material (`MATERIAL_MARKER`) so import reads it back by name
  (`SurfaceExtras.named_material`); files with no marker match nd and Vd as before.
- Fields given as image heights become angles (`c.zmx_import_fields._field_angles_deg`, OL's chief rays,
  which go through the paraxial pupil's centre). Real image heights with the fields filling a stop (real
  aiming): `refine_image_height_angles` solves each angle again (secant, RayCrafter's own chief ray, through
  the stop's centre) until it lands on the height, as Zemax's does (#204); a note gives the new angles. Aiming
  off/paraxial: OL's angle already does, left alone.
- Media (#189, #181): in `_lenses_from_surfaces` a glass `zmx_media.medium_for_glass` accepts (model
  glass, water) is a medium (`_medium_if_one`: the surface's COMM carries `MEDIUM_MARKER`, or no
  marker and it is water / a built-in's numbers followed by glass / runs to the image; any other
  model glass followed by glass is a lens layer; behind a paraxial surface and surface 0 always): behind a
  lens's or window's back surface -> its `medium_after`; after a flat surface with no lens -> a
  `MediumFace` -> an aperture holding it; an object's -> `source_medium`. So an image in a model
  glass from a flat face or after a lens is an image in a medium (`focusing.real_focus_z` works).
  Glass that cannot be a medium up to the image (catalogue glass, or a curved front) still gets
  a flat face at the image (#178; gap 0, an edit that moves that lens restores
  `MIN_IMAGE_GAP_MM`), with a note. A flat plate of a window material (equal round apertures)
  is a window (`zmx_media.window_from_plate`).
- Export of media: each gap's medium is the glass of the surface in front of it, written as
  `___BLANK` (n_d, V_d), and that surface gets the comment `MEDIUM_MARKER` (`zmx_export.mark_media`,
  surfaces from `zmx_media.medium_surface_numbers`; an existing COMM keeps its text, marker
  appended; `SurfaceExtras.marks_medium` reads it back); the image surface's glass line is taken out (`take_out_image_glass`); a
  mirror in a medium is refused (`zmx_fold_export.check_foldable`); `left_out_of_zmx` says the
  dispersion is estimated and that window coatings are not kept.
- `c.zmx_import._read_optic` doubles a floating stop's size (OL workaround).
- `c.zmx_import_fields.mark_stop`: a file's stop on a lens surface makes that lens the stop; the flds fill
  it if the file's aiming is real (see RAIM) unless it is the first lens's front. `stop_in_air` / `settle_stop_in_air`: a stop in air
  behind the first lens becomes a stop aperture (real aiming: the flds fill it), sized (when the file gives none and
  the aperture is not FLOA) twice the on-axis marginal ray's height there, as real aiming
  fills (`marginal_ray_radius_at_stop_mm`), not its drawn DIAM. Other round air
  apertures behind the SP become set apertures, blocking or not (`apertures_from_air`, #22).
  At/in front of the SP such an aperture narrower than the beams narrows them when every
  fld is a collimated on-axis beam (`narrow_beams_to_front_aperture`, run before `galvo_fields`).
  Left out with a note: at/in front of the SP otherwise (incl. a stop in front, which sets the SP),
  obscurations and elliptical (`SurfaceExtras.unsupported_aperture`), off-centre (OBDC), size 0,
  two at one z (the wider goes), or not fitting beside a lens (`gaps.touching_gap_mm`, a
  catalogue lens may be thicker than the file's). SQAP -> inscribed circle, CLAP r_min>0 ->
  outer circle, both noted. An aperture on the IMG surface: a round centred one is
  `OS.image_semi_aperture_mm` (`image_surface_semi_aperture`, #225; no element, the focus plane
  stays), any other (SQAP, ring, off centre, obscuration) is left out with a note. Export writes
  CLAP on the last surface (`write_image_aperture`). `make_room_for_image` (any last aperture, stop incl.) keeps the
  image `MIN_IMAGE_GAP_MM` behind it. Rectangular openings stay round (#23).
- `c.zmx_export`: `save_zmx` refuses a bench with a black box (Zemax would need the vendor's
  file; #266). `save_zmx`: the OL system (`c.optic_builder.build_optic_for_beam` /
  `build_optic_for_object`) written by OL, then its text corrected for Zemax
  (`fix_semi_diameters`, `set_glass_catalogues` from the vendors' files and, for lenses with none,
  the catalogue `find_glass` finds each glass in,
  `set_paraxial_opd_mode`; see `optiland_fix.md`), then `set_gaussian_apodization` (`GFAC 1 1`)
  where `writes_gaussian_apodization` (Gaussian profile, and the file's pupil is the beam's
  edge: not under a scan mirror, not object points), then `set_afocal_image_space` if the output is
  afocal (`c.availability.has_afocal_output`). With beams that fill no stop and a source
  plane in front of the first surface, the file's stop is a new surface in air at the source
  plane (`source_plane_stop_gap_mm`, `put_stop_at_source_plane`). The system written has no
  mirrors (`without_mirrors`); their folds are inserted last (below). Writes to a scratch file
  first, so a refusal leaves no file.
- `c.zmx_fold_export`: `insert_folds` puts each fold mirror (COORDBRK, MIRROR, COORDBRK) into
  the text from its path z and the path z of the text's surfaces (so it works with and without
  the stop surface at the source plane; ties in z follow the bench's order). The inverse of
  `c.zmx_unfold`: signs reversed after an odd number of mirrors, tilt from `turn_deg` for the
  file's axes there; turn 0/90/180/270 only (`check_foldable`, `ValueError`). A flat dummy
  surface at the start of the axis goes before a mirror in front of the first surface of an
  infinite object. Only the SURF lines are renumbered: Optiland's text has no other numbered
  reference (STOP is inside its block). Zemax's own folds pick the second break's tilt up from
  the first (a PPAR line, by surface number); we write the same value twice instead.
- `c.zmx_left_out`: `left_out_of_zmx` (what a design uses that ZMX cannot hold), `left_out_message`;
  a tilted beam with `round_across_beam` (when it has an effect) is listed (#208).
- Format 23: a beam's `round_across_beam`, the scan mirror's `underfilled` and
  `laser_diameter_mm` (#208), `stop_fill_fraction` (#204); `_upgrade_from_version_22` sets the
  defaults. Format 24: a beam's `angle_x_deg`, `offset_x_mm` (#210; `_upgrade_from_version_23` sets 0).
  Formats 23 and 24 are unreleased (v0.0.8 has 20).
- `c.zmx_reimport`: Re-import Original ZMX (#61): `reimport_original_zmx(state, catalog,
  discard_changes)` writes `imported_from`'s bytes under their file name (`original.zmx` if it
  has none) to a temp folder, runs `c.zmx_import.load_zmx`; `ValueError` if not a ZMX import or
  `modified_since_import` without `discard_changes`. `why_cannot_reimport`.
  `OM.reimport_original_zmx` replaces ONLY the bench, as an undo step: project file, named
  designs and `chosen_design` stay, the design is unsaved if it differs from what was saved
  (unlike `OM.load_zmx`). Front ends: `Bench.reimport_original_zmx`, tool of the same name,
  File > Re-import Original ZMX (`g.file_actions.reimport_zmx`; asks only if modified; redraws
  with `show_new_design`, not as a fresh design). Not done: showing what the importer now does
  differently from `imported_design`.
- `tests/data/zemax`: files Zemax saved; `test_zemax_values` compares RayCrafter's rays with
  the numbers in them.

## Rules and pitfalls
- Reloading an export in OL or RaCr proves little: reader and writer can share a mistake. Only
  Zemax says whether a file is right.
- Exports are UTF-8, which Zemax reads as a single-byte encoding: keep them ASCII (or move to
  UTF-16 with a byte order mark before writing any other text).
- New OS field -> save and load it here; bump `FORMAT_VERSION` if old readers would misread;
  old files must still load.
- Fold export is checked three ways, never against its own reader alone: Optiland's surface
  positions and real-ray hits in the written file against the straight system's
  (`test_zmx_fold_export`), the importer's unfolder, and a golden file written before folds
  existed (`tests/data/zmx_export`, designs with no mirror are byte for byte as then).
- Imported lens sizes (unmatched lenses, #148): a surface with a file aperture (or a floating one,
  `zmx_import.floating_aperture`, #223: a lens face whose DIAM has 1 as its second word and no
  CLAP/FLAP/SQAP) has it as its own `semi_aperture_mm`, else None; `PlacedLens.semi_aperture` is the widest: max of the file's
  apertures and the DIAM of surfaces with none (default 12.7 if neither). Never narrower than
  a surface's own, and a surface with none blocks no more than the old min() rule did. A
  catalogue lens keeps its catalogue sizes (`_same_apertures` compares per surface).
- ZMX import is lossy and reports every simplification as a note; it refuses tilts,
  decentres, mirrors that are not simple folds (COORDBRK, flat MIRROR, COORDBRK with equal tilt
  about x or y only) and surfaces other than spheres, conics and even aspheres without an r^2
  term. ZMX files carry no detector or back aperture.
- Zemax's local z points AGAINST the light after an odd number of mirrors, and its tilts are
  in that frame: the second fold's turn is not the first's. Never "fix" a sign in
  `c.zmx_unfold` without `test_zmx_unfold`'s check against Optiland's own surface positions
  (`position_in_gcs`), for both axes, both signs and two folds.
- A mirror's outline comes from its SQAP, ELAP, CLAP/FLAP, then DIAM (Zemax does not block at
  DIAM, so the mirror is the larger of it and what the file's rays need); with none, it is
  round and sized to the file's rays. Surface numbers shown to the user are the file's.
- A fold never moves the source plane: beams are defined at the stop or first lens as ever,
  and mirrors may stand in front of them (`placement.source_plane_problem`). Several
  configurations (MNUM): the saved one is imported, with a note.
- A spherical or toroidal image surface is imported as the two image radii (`_image_shape`,
  #191); an aspheric or conic one, or one inside glass, is made flat with a note.
- Project format 12 and user part format 2 added each surface's conic and coefficients
  (`add_missing_surface_keys` upgrades older ones).
- User part format 13 keeps each element's role (`ROLE_KEYS`: `is_stop`, `is_back_aperture`,
  written with `on_bench` False too, #308); older parts load with neither
  (`user_parts._add_missing_roles`).
- Formats 13 and 14 (user parts 3 and 4) added a surface's own aperture and stop (#146). The log's
  #146 entries number them 12 and 13, as on that branch: files from it open too, as every
  upgrade from 11, 12 and 13 adds all the missing keys.
- After Import ZMX the design counts as saved. "Lock focus" is not stored in files.
- Known gaps parked as issues (#10, #11, #12, #24; detector
  not in ZMX #105).

## Log
### 261124 Loading ZMX matches lenses against the catalogue (#8)
D: each run of glass surfaces becomes a lens, looked up in the catalogue (curvatures,
thicknesses, glasses, both ways round) so part numbers and flips come back; unmatched =
"Imported lens N". Paraxial surfaces -> paraxial lenses. Aspheres, conics, mirrors, tilts
refused. Flds rebuilt from EPD, object distance, angles, wavelengths; simplifications reported.
W: matching keeps designs editable as catalogue parts. Lossy parts parked (#11, #12).

### 261124 ZMX flds aimed through the stop (#18)
D: stop in air in front of the first lens -> each fld's offset = (stop to lens) x tan(angle), so
its chief ray crosses the axis at the stop; EPD scaled to the beam width at the lens. Otherwise
centred on the lens.
W: scanning systems pivot at the scan mirror; then RaCr matches OL's trace of SMOD4.5 exactly.
Field curvature and MTF still ignore the pivot (#24, #10).
N: offset rule superseded by 261126 SP (bench.md): import puts SP at the stop (offset 0, EPD as is).

### 261124 Imported lens sizes kept; differences from Zemax reported (#20)
D: a lens keeps its catalogue size, or the file's drawn size (DIAM) if it has no aperture, though
Zemax blocks rays only at apertures. A note says when RaCr therefore blocks rays Zemax passes.
SQAP, DIAM, COMM read from the file text (OL 0.6.3 skips them).
W: Rob's choice. Widening lenses to match Zemax rejected: drawn size is often real (SMOD4.5
objective back aperture); resizing would hide clipping.

### 261124 Imported flds coloured by angle (#21)
D: several field angles -> one colour per angle, Zemax order (`palette.FIELD_COLOURS`). Extra
wavelengths share the 0 deg fld's colour.
W: Rob's choice; wavelength colours could not tell flds apart. Same for RaCr-made flds is #25.

### 261126 Project files embed the ZMX they came from (#40)
D: `imported_from` on OS keeps the file's exact bytes (base64), name, SHA-256, importing version
and import notes. Record only, never loaded; replaced by next import, cleared by New. Always
embedded.
W: import is lossy and improving: allows re-import, reproducing import bugs, regression tests.
Path/hash only rejected (files move). Rob agreed.

### 261126 Imported projects keep the design as imported, until forgotten (#40)
D: `imported_from` also stores the bench as the importer made it, so RaCr can tell if the design
changed since import and what a newer importer does differently. "Save Without Original ZMX"
(`save_project(forget_import=True)`) drops it. Bench file methods in `design_files.py`.
W: the original file alone only says where a design started; a hash of the bench says that, not
what, changed. Rob's choice.

### 261128 Project format bumped once per issue; ZMX colours follow a rule (#84, #86)
D: format 3 = `rays_per_field`, 4 = `colour_rule`, not one shared bump before the release.
W: loading is strict, so files saved while trying `dev` keep opening. ZMX colouring: optics.md
261128.
X: 261124 "Imported flds coloured by angle" (colours are no longer written into each fld).

### 261128 Project format 6: the detector (#91)
D: designs gain a `detector` key (null if none); older files open without one.
W: one bump per issue (Rob). Older RayCrafter must refuse rather than silently drop it.

### 261128 Project format 7: the aperture stop (#83)
D: elements gain `is_stop`, designs `fields_fill_stop`; older files open with neither.
W: one bump per issue (Rob).

### 261129 Project format 8: the back aperture (#44)
D: elements gain `is_back_aperture`; older files open with none. Why saved: see bench.md.
W: one bump per issue (Rob).

### 261129 Project format 9: named designs (#81)
D: top-level `named_designs` list of {name, note, design}; the design has `DESIGN_KEYS`. Older
files open with none. `read_project` gives bench and designs; `load_project` the bench alone.
W: one bump per issue (Rob).

### 261130 Project format 10: the scan mirror (#79)
D: designs gain a `scan_mirror` key (enabled, sizes, scan; an enabled one must match the
flds); older files open without one.
W: one bump per issue (Rob).

### 261130 Project format 11: the beam profile (#133)
D: designs gain a `beam_profile` key; older files open uniform.
W: one bump per issue (Rob).

### 261201 ZMX export corrects Optiland's text (#9)
D: `c.zmx_export` edits the file OL writes: fixed `DIAM` + `MEMA` on every surface with an
aperture, `GCAT` from the vendors' files, `PARM 2 1` on ideal lenses. `CLAP` kept. UTF-8 kept.
W: Zemax 2024 R1.03 reads OL's bare `DIAM` as automatic. RaCr cannot wait for an OL release.
Editing text keeps the workaround in one place and leaves `build_optic` (every redraw) alone.

### 261201 Exported stop at the source plane (#106, #9)
D: beams that fill no stop, source plane in front of the first surface: the file gets a flat
air surface there with `STOP`, EPD the beam's width there. Later surfaces number one higher
than in RaCr. Offsets still not written. Rob's choice, after comparing both in Zemax.
W: Zemax turns tilted beams about its one stop; with it on the first lens the 4f scan system's
5 deg beam landed 19.6 mm from the axis instead of on it.

### 261201 Project format 12: aspheric surfaces (#2)
D: each surface gains `conic` and `aspheric_coefficients`; user parts are format 2, and version 1
is still read. The surfaces themselves: optics.md 261201.
W: one bump per issue (Rob).
N: `c.project_file` is just over 1000 lines; split off the upgrade steps when it next grows.

### 261201 Project format 12: a clear aperture for each surface (#146)
D: each saved surface gains `semi_aperture_mm` (null: the lens's); older files open with null.
User parts become version 2, and version 1 still loads.
W: one bump per issue (Rob).

### 261201 Project format 13: a lens's own stop (#146)
D: each saved surface gains `is_own_stop`; older files open with false. User parts: version 3.
W: bumped again within #146 so that files saved while trying format 12 keep opening.

### 261201 Export ticks Zemax's Afocal Image Space for an afocal output (#124)
D: `c.zmx_export.set_afocal_image_space` makes the seventh number of `FTYP` 1 when
`has_afocal_output` (the nearly-afocal test of #130, also behind the distortion of #124). Rob
agreed. Import ignores the flag.
W: without it Zemax measures distortion of the 4f scan example on the image plane (557.5 %);
with it on the leaving angles (-0.2416 %), as RaCr does. Found by saving the system from
Zemax with and without the box: `FTYP`'s seventh number and `HYPR` changed; a file with only
the first reads as afocal, one with only `HYPR` does not (Zemax checks, round 04).

### 261202 Save ZMX lists what the file leaves out (#173)
D: `c.zmx_left_out.left_out_of_zmx` lists the parts of a design that a ZMX file cannot hold
(other fields' widths, vergences, offsets, colours, wavelengths; assemblies; detector; back
aperture; Gaussian profile; scan mirror; named designs). `OM.save_zmx` returns the list; the
window, `DesignTools.save_zmx` (`left_out`) and `Bench.save_zmx` (a `UserWarning`) tell the user.
Rob agreed. Stores nothing; the file is unchanged.
W: cheapest answer to #11 #12 #105 #110 #111 #140 #134: no ZMX place for them, so say so. Storing
them in `NOTE` lines is a later option (#173) and needs a check in OpticStudio.

### 261202 An image inside glass gets a flat back face at the image (#178)
D: glass up to the image surface ends in a flat face there, gap 0, with a note. Rob agreed, "for
now"; a real image-space medium is #181.
W: ray positions on the image are exactly the file's, and it needs no new state. Autofocus
refuses while the focus is inside the glass, and so are PSF, Strehl and wavefront unavailable
then (they need a focus behind the last element).

### 261202 A stop in air behind the first lens is imported as a stop aperture (#180)
D: size from a round aperture there, else the floating stop's size (flds fill it), else the
larger of DIAM and the file's rays, rounded up to 0.01 mm. With an entrance pupil the flds do
not fill it, and it is left out if it would block any. Image moved back to 1 mm behind. Rob
agreed.
W: Zemax blocks nothing at a bare DIAM. Filling it with an entrance pupil would change the
beams; keeping a stop that clips tilted beams would show vignetting the file has not.

### 261202 Surfaces Zemax ignores are taken out of the text (#182)
D: a surface whose sixth `HIDE` number is 1 is dropped with its thickness by `c.zmx_unfold`,
with a note. Not yet confirmed in OpticStudio.
W: OL traces them. In one file, leaving them out gives its stored image semi-diameter to 1 nm;
tracing them gives twice that. None of the catalogue files sets the flag.
N: 261202 confirmed in OpticStudio 2024 (24.1.3): its API reports those surfaces ignored, Rob saw
them greyed out, and RaCr's rays at the stop match to 1.2e-8 mm (evaluation `relay_custom_spha`).

### 261202 Project format 17, user part format 7: windows (#185)
D: element type "window" holds its spec (diameter, thickness, material, coating), not surfaces;
rebuilt by `c.windows.make_window`. A model glass may be given at the e line. Old files: no change.
W: the surfaces follow from the spec; storing both could disagree.
N: `c.project_file` is now ~1160 lines; the split of the upgrade steps (261201 note) is still due.

### 261202 Upgrade steps split off into `c.project_upgrades`
D: the format upgrade steps moved out of `c.project_file` (1163 -> 973 lines). Rob asked.
W: the 261201 note; the steps are self-contained and only grow.

### 261202 Project format 18, user part format 8: media (#186)
D: every element saves "medium_after" (parts too, for their inner gaps), a design
"source_medium"; older files get air. An NA is checked against the SP medium after loading.
W: the medium belongs to the gap, which the element in front holds, as with locks.

### 261202 Project format 20: two image radii; toroid ZMX written and read by us (#191)
D: "image_tangential_radius_mm", "image_sagittal_radius_mm" replace "image_radius_mm" (never
released). `c.zmx_toroid` handles the image's TOROIDAL lines until OL PR 1181 is released.
W: OL 0.6.3 writes PARM 1 as a curvature and reads the radius from the wrong PARM.

### 261202 `c.zmx_import` split by section
D: fields and stop -> `c.zmx_import_fields`, apertures and rays -> `c.zmx_import_apertures`,
file extras and shared records (`SurfaceExtras`, `ClearAperture`, `AirAperture`,
`SurfaceGrouping`, `FIRST_SURFACE_Z`) -> `c.zmx_import_surfaces`, so no new module imports
`c.zmx_import`. No behaviour change. Rob agreed (plan for #22 #148 #65).
W: 1314 lines, and #22, #148 and #65 each add to it.

### 261202 Apertures in air are imported as apertures (#22)
D: every round aperture in air behind the SP (SQAP: the circle inside it; annulus: its outer
circle) becomes a set aperture, blocking or not. Left out with a note: in front of or at the SP,
obscurations, elliptical, off-centre, size 0, wider of two at one z, ones that do not fit beside
a lens. The image is moved behind any last aperture. Rob agreed.
W: the bench should match the file; leaving them out let through rays Zemax blocks.

### 261202 Re-import Original ZMX is an undoable edit of the bench (#61)
D: `c.zmx_reimport` imports the embedded file again; OM replaces only the bench, as an undo
step. Project file, named designs and undo stay; refused if modified since import unless
`discard_changes`. Rob's choice.
W: copying Import ZMX (fresh, saved, no project) silently lost a project's named designs.

### 261202 Imported lenses keep each surface's clear aperture (#148)
D: an unmatched lens: each surface with a file aperture (CLAP/FLAP; SQAP its inscribed circle)
gets it as `semi_aperture_mm`, others None; lens size = max(file apertures, DIAM of surfaces with
none), default 12.7. Annular, off-centre and obscured lens surfaces: outer circle / left out, with
a note (they were silent). Notes on blocking are per surface. Matching complete designs dropped
(Rob, #173: an export is not meant to come back).
W: the old size was min(file apertures): it blocked more than Zemax at wider surfaces. Max keeps
`PlacedLens.semi_aperture` the widest (its documented meaning, used for outlines and the edge).
Lens-building code moved to `c.zmx_import_lenses` to keep `zmx_import` under 800 lines.

### 261202 A finite object is imported as object points (#65)
D: a real finite object (thickness > 0) gives object points: SP at the object, gap unlocked;
heights from OL's chief ray of each field (any field type), NA from its on-axis marginal ray (any
aperture type). Simplified, with notes: the chief ray aims at the first lens centre (a stop
elsewhere is noted with the miss in mm; the flds fill the stop only for FLOA); an object in glass
is refused (OL ignores it); a virtual object stays a converging beam.
W: diverging beams gave the rays but no object heights, magnification or fixed object.
X: 261124 "Loading ZMX matches lenses against the catalogue" (only its fields part).

### 261202 Export writes a Gaussian profile as apodization factor 1 (#140)
D: `GFAC 1 1` (before `GCAT`) where the file's pupil is the beam's edge: stop at the SP with EPD =
beam width, or a filled stop. Under a scan mirror with no filled stop: left out, with the reason.
Syntax inferred (Zemax files carry `GFAC 0 0`: factor, type), not yet confirmed in OpticStudio
(zemax_interop `round_apodization_01`).
W: Zemax's Gaussian amplitude exp(-G rho^2) with G = 1 is RaCr's exp(-2 rho^2) intensity; OL writes none.
N: 261203 the Zemax check is now `evaluation`'s `apodization_*` designs.

### 261203 ZMX media and windows (#189, #181)
D: a model glass or water in a gap is a medium: `medium_after` of the lens or window in front, an aperture at a flat wall with no lens, `source_medium` for the object. Export writes media as `___BLANK` (n_d, V_d), and marks each surface where a medium starts with the comment "RayCrafter medium". Import: marker -> medium; no marker -> water, a built-in's numbers, glass up to the image; any other model glass followed by glass stays a lens layer. The image-surface glass line is dropped. A flat plate of a window material is a window.
W: replaces the #178 flat back face where a medium can hold the glass, so autofocus, PSF, Strehl, wavefront and MTF work on the chamber (Zemax: wavefront 0.1462 against ours 0.1461). A model glass followed by glass is a medium or a cemented layer and the file alone cannot say which; our own files say so, Zemax's are read by the safe rule. Catalogue glass cannot be a medium and keeps the flat face. Rob's choice (marker plus safe rule).

### 261203 An object in a glass is imported (#189)
D: a finite object in a model glass or water is an object point in that source medium; NA = n sin(theta) of the marginal ray.
W: Optiland traces the glass on surface 0 (checked in #189), so the old refusal was unnecessary.
X: 261202 A finite object is imported as object points (its refusal of an object in glass).

### 261203 A galvo in collimated light is imported as fields (#168)
D: one scanning mirror, first in the path, from a Zemax file: mirror kept at rest, each
configured angle a beam pivoting on its centre, direction from the exact reflection, turned
about the axis into y (RaCr beams tilt in y only), with a note. Rob's choice.
W: exact for round optics after it (TWINKLE scan lens: image radius to 0.14 um of Zemax);
x+y tilts in OS (#136) rejected for now. Beams were D wide in the SP plane, not across
themselves: RMS spot 1.8% and wavefront 5% under Zemax at 8 degrees, noted.
N: 261203 fixed by `round_across_beam` (#208): spot matches Zemax, the note is gone.

### 261203 ZMX import reads Gaussian apodization (#199)
D: `GFAC G 1` -> Gaussian beams with F = 1/sqrt(G), only where the beams are as wide as an
EPD or fill the stop; otherwise uniform, with a note. Zemax read `GFAC 0.25 1` as factor 0.25.
W: dropping it silently was the main MTF difference on SMOD4.5 (0.078 on axis; 0.008 with it).

### 261203 A stop on a fold mirror is moved where it moves no ray (#205)
D: with ENPD, object at infinity, all fields on axis and ray aiming off, a STOP on a fold mirror
(or the galvo's) is accepted: it moves to the first surface after the object, with a note.
Anything else is refused as before.
W: the beam is then a cylinder about the axis wherever the stop is; Optiland needs some stop.

### 261203 A narrow aperture in front of collimated on-axis beams sets their width (#207)
D: a round centred aperture at/in front of the SP narrower than the beams makes the beams that
wide (with a note), only if every fld is collimated and on axis (a galvo's incoming beam is).
W: Zemax clips there: in the TWINKLE excitation file 270 of 331 pupil rays are vignetted at the
2 mm aperture, and its spot.txt at 0 and +10 degrees (0.0460, 0.1244 um) match RaCr with 2 mm
beams (0.0459, 0.1222), not 4.39 mm. Its `configurations.csv` RMS columns do NOT clip (they equal
the RMS of all 331 rays): compare with the per-angle `spot.txt` / `wavefront_map.txt` instead.

### 261203 A tilted flat plate in collimated light is imported untilted (#206)
D: SCBD front tilt (word 1 = before surface) and back tilt (word 2 = after), flat plate in air, is
imported untilted, if tracing every field to the plate gives under 0.01 waves of astigmatism for
the tilt: A = t (n^2-1) sin^2 i / (n^3 cos^3 i') (foci separation, checked to 1% against Optiland),
RMS = A u^2 / (4 sqrt 6) for marginal rays u from the chief ray, at incidence tilt + chief angle.
W: excitation dichroic: u = 0.03 degrees, 1e-5 waves. Zemax's decentre (-0.37 = the ray shift 0.365)
does NOT restore the axis: its axis moves t sin 45 = 0.78 mm, so beams leave 0.78 mm off axis
(Zemax's chief slope 0.108 at its f = 7.2 objective confirms); noted, not modelled (no effect on
an ideal objective's spot).

### 261203 The TWINKLE excitation file is tested against Zemax (#175)
D: `tests/data/zemax/twinkle_excitation.zmx`: chief ray to 1.5 um, RMS spot to 2% + cos(angle)
(#208 will tighten), RMS wavefront to 0.0045 waves absolute (Zemax's differ by up to 0.0038).
W: Zemax's wavefront is asymmetric in the angle (0.0129 / 0.0149 at -10 / +10) as its grid covers
only the part of the pupil that gets through, on opposite sides; the beam's x tilt is lost here.
N: 261203 with `round_across_beam` (#208) the spot is within 1.0% of Zemax up to 8 degrees, 4.7%
high at +-10 (was 1.8% low; cause unexplained, x tilt lost?); wavefront unchanged.

### 261203 Imported fields fill an interior stop, whatever the file's ray aiming (#204)
D: a stop behind the first lens's front face is filled (`fields_fill_stop`); a stop in air with no aperture of its own is made 2h (h: on-axis real marginal ray at the stop). Front stops keep the file's pupil. Notes say where aiming/pupil size are approximated. Rob's choice (merge now, Zemax checks next).
W: unfilled, beams were centred on the first lens (chief ray lost at the edge in 6 of 9 patent lenses); filled = Optiland real aiming to 0.01% RMS. Zemax checked on axis only (relay_custom_spha, 0.02%); off-axis Zemax checks to follow. A pupil-fraction state field was rejected for now (OpticalState change).

### 261203 Imported fields follow the file's ray aiming (#204)
D: real aiming (RAIM 2) fills an interior stop, as before. Aiming off, paraxial or absent, with an object at infinity, aims each beam at the centre of the paraxial entrance pupil (diameter from Optiland's paraxial EPD, offset -(z_EP - source_z) tan(angle)), as Zemax does with aiming off, and a stop in air without an aperture of its own is not made an element. Finite objects, virtual objects and folds keep filling (ObjectPoint cannot aim at a pupil). Rob's choice.
W: the filled stop overstates vignetting where the file does not aim (US08964096-2: chief rays now equal Optiland's aiming-off to 1e-3 mm; its spots differ as RayCrafter's lens rims, sized by Zemax with the file's vignetting factors, block rays Optiland lets through). Paraxial aiming (RAIM 1) is approximated by the same.
X: 261203 Imported fields fill an interior stop, whatever the file's ray aiming (#204)
D2: a filled stop wider than the file's pupil gets stop_fill_fraction = h/R (h: on-axis real marginal ray at the stop; R: the stop's radius), so spots match Optiland real aiming.

### 261203 A file with only ignored surfaces is aimed at the pupil like any unfolded file (#212)
D: `load_zmx` aims at the paraxial entrance pupil (aiming off or paraxial, object at infinity) when the unfolding found no fold mirror and no galvo, i.e. also for a file whose only edit is leaving out ignored surfaces (and untilting plates). Before, any unfolding made the import fill the stop.
W: relay_custom_spha (RAIM 0, four ignored surfaces) was filled at its air stop; its fan then differed from Zemax's by 1.8 um from the filled stop's pupil mapping (the relay's spherical aberration), not 1e-8 mm as with the Zemax's uniform entrance pupil. Now exact (0.0 mm with no stop element and the image where Zemax has it).

### 261203 The lens-rim note looks at the galvo's beams too (#214)
D: after a galvo's angles became fields, `with_galvo_beams` traces each beam from the middle of
the mirror at rest, along its true direction (x and y components), through the file's Optiland
system (surfaces in front of the mirror skipped; `RayExtent` merged), so the rim note for surfaces
with no aperture in the file names the mirror tilts that reach beyond the rim. Nothing else changes
(imports of every test and evaluation file are identical).
W: #214 said that Zemax lets the TWINKLE excitation beam at +-10 degrees through the tube lens. It
does not: the tube lens has `FLAP 0 25.4` on every face, Zemax vignettes there (its chief ray has
`vignetteCode` 1 in `rays_at_image.csv`; 47 of the 61 rays that pass the 2 mm aperture are cut at
surface 23), RayCrafter blocks as well (about 36 of 70 spot rays pass), and Zemax only still
reports the vignetted chief ray's position where RayCrafter has no chief ray. So the "no chief ray
at +-10" row is not a rim difference; the check is general (a file without the FLAP gets the
note: tested).

### 261203 Glass names are looked up in the file's GCAT (#213, #216)
D: import takes a glass by exact name in the catalogues of the file's `GCAT` line (`c.glass_catalogues`); a name none has refuses the import ("Surface N: The glass X is in none of the catalogues searched ..."), as does one the bench would read as another glass (the bench keeps names only). Water/oils stay RayCrafter's own data. Export is unchanged in form, but the glass data (and so the index) of B270, K50 ... changed, see the PR.
W: the window materials (`zmx_media.WINDOW_GLASS_CATALOGUES`) now list MISC for SILICA/CAF2 because that is where Zemax has them.

### 261203 A galvo's beams keep their x direction (#210)
D: `galvo_fields` makes `angle_deg` = atan(dy/dz), `angle_x_deg` = atan(dx/dz) and offsets in y and x
(`BeamField.offset_x_mm`), no longer turning beams into y; the project file holds both keys
(FORMAT_VERSION 24, upgrade adds 0). `zmx_import_fields` reads angle fields' x (XFLN), `save_zmx`
writes it (abs of both, as y was). X: 261203 A galvo in collimated light is imported as fields
(its turn into y; its other decisions stand).
W: the scan line's bow (x ~ y^2) is in the chief rays' x; Zemax and RaCr then agree on (x, y).

### 261203 Image-height fields meet their heights through a filled stop (#204)
D: for fields given as real image heights where the fields fill the stop, the import solves each beam
angle again with RayCrafter's own chief ray (through the stop's centre) so it lands on the file's height.
Optiland's angle used its chief ray through the paraxial pupil's centre. US005899585 (Zemax run): chief ray
5.9 um off at 21.6 mm and its angle 0.008 deg off; now under 0.001 um (every ray of the grid within 0.04 um of
Zemax's at all three fields). Aiming off/paraxial: unchanged (same ray as Optiland's).
W: it is the file's definition (Zemax solves the height with its own aiming); a per-design offset would
not do. Found on the way, not done: US08964096-2's other differences are Zemax's vignetting factors (VDY,
VCX, VCY), see the issue #204 comment; sweeps (`fields.swung_to_angle`) keep a beam's offset, so with
aiming off they pivot at the source plane, not the paraxial pupil.

### 261203 An aperture on the image surface is left out, with a note (#225)
D: `zmx_import_apertures.note_image_surface_aperture` says so, and whether any of the file's own rays
(`RayExtent` at the image surface) lie outside it. Not imported as an element: it must stand
`MIN_IMAGE_GAP_MM` before the image, and an element at the image with the image moved back (as
`make_room_for_image` does for a last aperture) moves the focus plane. Only twinkle_collection has one
(`CLAP 0 2.5`, surface 17; it blocks rays beyond 2.5 mm, the file's reach 2.9 mm).
N: the fix needs `OS.image_semi_aperture_mm` (None = none; Optiland clips at an aperture on its image
surface: checked, twinkle_collection 10 deg 25 -> 13 rays of 127, as Zemax's 155 of 1261 at -10 deg).
Touches state, project file (format bump), `optic_builder._add_image_surface`, ZMX both ways, the
window. Waits for Rob's OK.

### 261203 Vignetting factors, the sweep pivot and an image-surface aperture: project format 25 (#222, #224, #225)
D: `BeamField.vignetting` (`VignettingFactors`: VDX VDY VCX VCY VAN; px' = VDX + (1-VCX) px, after the
tilt VAN), `BeamField.pivot_z_mm` and `OS.image_semi_aperture_mm`; one FORMAT_VERSION bump (25, the
upgrade adds the defaults). ZMX import reads the factors and the image CLAP (replaces the 932b156 note
for round centred ones), export writes both. Rob approved (2026-12-03); the factors are read only in the
window ("from the file; RayCrafter otherwise finds the light itself"), the clear radius is editable.
W: US08964096-2's window (x +-0.6 from VCX alone) is not what its apertures cut, so only the same window
reproduces Zemax's chief ray, fans and spots (evidence in #222). VAN's direction is a guess (no file uses it).
N: the image CLAP stops nothing in the trace (see optics.md 261203): Zemax's fans and spots are not cut by it.

### 261204 Built-in media are written as a model glass of nd and Vd: Zemax's index differs by 4e-6 (#240)
N: with `c.model_glass` RayCrafter's model glass is Zemax's (optics.md 261204), but water (Daimon)
and diamond (Peter) are real data written as `___BLANK nd Vd 0`: Zemax's model of them differs at 550 nm by
3.5e-6 (water) and 5.8e-6 (diamond), and by 1e-3 at 920 nm. A fit of (nd, Vd, dPgF) over F to C leaves
6e-6 (water) and 2e-5 (diamond); exact at up to 3 wavelengths. Done in 261205 (#241).

### 261205 Built-in media and window materials are written as a model glass fitted to their index (#241)
D: `zmx_media.model_glass_for` -> `model_glass.fit_model_glass`: least squares of A + B/lambda + C/lambda^3.5
over a 61-point F to C grid (more if the design's wavelengths lie outside), the design's wavelengths weighted 100;
the three numbers (nd, Vd, dPgF) follow by inverting the model's 3x3 constants. Falls back to d-line nd, Vd, 0
if the fit is no glass (Vd <= 0). Applies to every `_named_media()` material and DIAMOND, BOROFLOAT33. The glass
surface's COMM gets `RayCrafter material NAME` (`zmx_import_surfaces.MATERIAL_MARKER`); import returns that
name for a model glass carrying it. Old files (no marker) still match by nd, Vd as before.
W: Zemax has no catalogue entry equal to RayCrafter's data (MISC WATER is a different formula, nd 1.333044,
0.4 to 0.7 um only; no diamond). No Zemax file can hold a formula inline, so the model glass is the only
self-contained form. Zemax minus RayCrafter for the immersion designs (550 nm only): 4e-9 (water) and 1e-8
(diamond) at 550 nm; F, d, C within 7e-6 (water), 2e-5 (diamond); at 0.92 um 6e-4 and 1e-3 (it is not a design
wavelength; before: 1e-3, 2e-3). Several wavelengths: exact at up to 3, 1e-4 at four across 450 to 920.
A marker, not matching numbers: ISO_OIL is within 1e-4 of Cargille LDF, so a fit cannot be told by numbers.
N: changes the .zmx of the evaluation's immersion_achromat_into_water, immersion_diamond_window,
immersion_ideal_lens_into_water, immersion_object_under_coverslip: they need a new Zemax run.

### 261204 A fixed DIAM on a lens face is a floating aperture (#223)
D: `SurfaceExtras.fixed_semi_diameter` (DIAM's second word is 1); `zmx_import.floating_aperture` gives a lens face (not the stop,
not mirrors, paraxial or air-only surfaces) with no CLAP/FLAP/SQAP an aperture of radius DIAM. So no "no aperture, Zemax blocks no rays" note there.
W: US005899585 has no FLAP line and 20 faces with DIAM x 1 0 0 1; Zemax's prescription lists "Floating Aperture, Maximum Radius = DIAM" on exactly those.
Not a rule for every DIAM x 1: SMOD4.5's surfaces 1 (stop), 2 (mirror), 20 (air) and 21 (paraxial) have it and Zemax lists none. Why Zemax adds one here
(the file's `FLOA` header, an old writer) is not known; a lens face outside this evidence is a guess. Masks at Zemax's rays at 15.12 and 21.6 mm are the same as before.

### 261204 The evaluation plane is saved, not exported to ZMX (#245)
D: FORMAT_VERSION 26: `evaluation_plane_separate` + `evaluation_z_mm` (null if never placed; any number, as
edits may have moved the plane out of the way since); older files upgrade to coupled. ZMX export leaves it
out and says so (`c.zmx_left_out`); import never sets it.
W: Rob's decision 2 (part of the design). A ZMX file has one image surface; the natural later home would be a
dummy surface at the EP whose analyses Zemax runs with a "Surface" setting (the evaluation repo's
`make_zemax_reference.py` must gain that step for stage 5), not part of the exported design.

### 261206 Project format 29: the colour rule may be automatic (#284)
D: `colour_rule_automatic` (bool) in every design (DESIGN_KEYS); `_upgrade_from_version_28` sets False. ZMX
export leaves it out (not an optics setting); a ZMX import starts automatic, then `update_automatic_rule`.
W: Rob (#284). Old files must look as they were saved, so they must not start switching rules.

### 261206 A fresh launch opens `default_design.raycrafter`
D: the file Rob supplied (`new_default.raycrafter`, format 29, one ACT508-200-A and more) is the design the app's first
window shows (no file argument yet exists, no session is restored). Untitled, unmodified. `OpticalModel()`,
`Bench()`, the MCP headless model, File > New (empty), File > New from Example and `MainWindow()` are unchanged.
W: Rob 261206: "From now on that is the design that opens on a fresh start of the software." Those others are
documented as "a new window starts with one ACT508-200-A" (Bench) but ~450 tests and scripts rely on the old
bench; changing them is Rob's call.

### 261206 The default design is the default bench everywhere
D: `OpticalModel()` (so `Bench()`, MCP headless, `MainWindow()`) starts with `default_design.raycrafter`; the argument
`add_default_lens` became `empty` (True = no lens, as File > New). `MainWindow()` without a model does not autofocus
(opens as saved); with a model it does. `start_default_design` removed. Tests about the ACT508-200-A alone build it
with `tests/act508.py` (`act508_model`, `act508_bench`).
W: Rob 261206: "Let's be brave and change everything: tests and API to the new default bench." Parsing the file (~1 ms)
is faster than the old `add_lens` start (~6 ms), so nothing is cached.
X: 261206 A fresh launch opens `default_design.raycrafter` (which left `OpticalModel()` and `Bench()` unchanged).
