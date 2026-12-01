# files: project files and Zemax ZMX import/export

## Scope
`c.project_file` `c.zmx_import`; ZMX export is `c.optic_builder.save_zmx` (optics.md); the
Bench file methods are `raycrafter.design_files` (scripting.md); File menu is `g.file_actions`.
Tests: unit `test_project_file` `test_zmx_import`; gui `test_files`.

## Map
- `c.project_file`: `.raycrafter` JSON (`raycrafter-project`, `FORMAT_VERSION`);
  `save_project`/`load_project`, `project_to_dict`/`project_from_dict` (`_design_to_dict`,
  `_design_from_dict`, `DESIGN_KEYS`), `element_to_dict`/`element_from_dict`; old versions
  upgraded step by step (`_upgrade_from_version_N` in `_UPGRADES`); `ProjectFileError`. Holds
  `imported_from` (the embedded ZMX + bench as imported).
- `c.zmx_import`: `load_zmx` -> `ZmxImport` (OS + notes). Sections: "what Optiland does not
  read" (OL workaround: SQAP, COMM, non-stop DIAM; see `optiland_fix.md`), lenses, catalogue
  matching, apertures and rays, fields.

## Rules and pitfalls
- New OS field -> save and load it here; bump `FORMAT_VERSION` if old readers would misread;
  old files must still load.
- ZMX import is lossy and reports every simplification as a note; it refuses aspheres, conics,
  mirrors and tilts. ZMX files carry no detector or back aperture.
- After Import ZMX the design counts as saved. "Lock focus" is not stored in files.
- Known gaps parked as issues (#10, #11, #12, #24; air apertures not imported #22; detector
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

### 261201 Project format 12: a clear aperture for each surface (#146)
D: each saved surface gains `semi_aperture_mm` (null: the lens's); older files open with null.
User parts become version 2, and version 1 still loads.
W: one bump per issue (Rob).

### 261201 Project format 13: a lens's own stop (#146)
D: each saved surface gains `is_own_stop`; older files open with false. User parts: version 3.
W: bumped again within #146 so that files saved while trying format 12 keep opening.
