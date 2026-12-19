# optomech: cage cubes the light passes through (#450)

## Scope
`raycrafter.optomech` (packaged parts, `raycrafter/optomech/data/*.json.gz`),
`scripts/make_optomech.py` (makes them from vendor STEP files), `scripts/optomech_check.py`,
`c.cage_cubes` (a cube on the bench: a live instrument). `PlacedCubeSection` is in `c.state`.
Tests: unit `test_optomech`, `test_cage_cubes`.

## Map
- `raycrafter.optomech`: `load_part` -> `OptomechPart` (body `Shape`: mesh + cuts; `clip`, a
  made-up holder; `holder_normal`; `channels`); `part_numbers`; `Channel` (entry and exit face,
  `holder` `EMPTY` / `OPTIC`, `turned`, `runs` of `OpeningRun`: radii at angles about the
  light's axis, depth from the entry face); `FACES`, `transverse_axes` (angle 0 and 90 degrees
  across a path; the same axes go on past a turn, unfolded). No Qt, no OCP.
- `scripts/make_optomech.py`: `PARTS` (part number, STEP file, cage, `holder` "frame" or
  "clip", the optic's size, an insert's STEP file: the DFM05R1's DFM05T1), `bore_centre`,
  `holder_normal`, `made_up_clip`, `mesh`, `ChannelCaster` (rays cast outwards from the path's axis at each depth; a folded path is
  measured unfolded), `drawn_cut`. Needs the CAD extra; slow (minutes a part).
- `scripts/optomech_check.py`: `draw_check`, a picture of a part's cuts and channels.
- `c.cage_cubes`: `KIND` (instrument `cage_cube`; inputs part, insert `MIRROR` /
  `DICHROIC_REFLECTS` / `DICHROIC_PASSES` / `NOTHING`, entry_face, roll in quarter turns,
  dichroic_thickness_mm; `assembly_name` = the part number), `build` (front section, then a
  `PlacedMirror` or a 45-degree tilted window or nothing, then back section),
  `bench_rotation`, `usable_entry_faces`, `orientation_problem`, `channel_planes` (binned,
  pruned opening planes), `section_planes`, `section_apertures` -> `CubeOpening` (Optiland
  aperture: a radius at each angle), `section_problem` (file check), `section_clear_diameter_mm`,
  `without_sections` (for ZMX), `cube_count`.
- `c.state.PlacedCubeSection`: part, entry_face, roll, holder, turned, from_mm/to_mm of its
  channel; one flat air surface per opening plane (`c.optic_builder`). Bends nothing
  (`bends_nothing`); never the stop or back aperture; file type `cube_section`
  (`c.project_elements`).

## Rules and pitfalls
- RayCrafter never reads STEP at run time and does not ship the vendor files: the script keeps
  only what the window and the optics need.
- A part's axes are its file's, moved so that the origin is where its bores' axes cross.
- The vendor files leave out faces (threads), so they are not solids. A ray that meets a face
  from inside the metal (`IntCurveSurface_Out`) has crossed a missing face: that radius is taken
  from the nearest depth (`_fill_unknown`). Cuts are not cut from the faces: they are the metal
  neither seen from outside along the plane's axes nor inside the straight channels
  (`drawn_cut`), so the drawing shows exactly the openings that clip the light.
- `holder_normal` points out of the holder's seat (the 45-degree face nearest the centre),
  towards the optic. The optic's face is taken through the centre even where the seat is not
  (DFM05T1: 0.6 mm off): only then is the turned beam centred in the exit bore. Light is
  turned only from the holder's side: from the other it would meet the optic's back.
- Only channels a beam of `SMALLEST_USEFUL_RADIUS_MM` gets through are kept: those are the
  orientations offered (Rob, 261219).

- A cube is a live instrument (`c.instruments`, `in_instruments_menu` False): its sections
  and optic change only through its inputs, so the user edits one thing. Sections keep no
  clearance from their neighbours (`gaps.closest_sag_difference_mm`): a curved lens may reach
  into a bore, and a tilted dichroic sits between sections.
- Opening planes are traced on every drag: `channel_planes` bins a channel into at most
  `BIN_COUNT` planes, each as narrow as the narrowest opening in its bin (clips at least as
  much as the metal), then drops planes no wider-bounded straight ray could hit. The holder and
  side ports sweep round the axis with depth, so few exact planes do not exist.
- A passing dichroic is a round plate (only round plates tilt, #425) as wide as the optic is
  long; the holder clips before its edge. A reflecting optic's outline is its real size.
- ZMX files leave the sections out (`without_sections`; their outlines are no Zemax aperture);
  STEP files leave cube bodies out. Both say so.

## Log
In `log/optomech.md`.
