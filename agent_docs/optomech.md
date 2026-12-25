# optomech: cage cubes the light passes through (#450)

## Scope
`raycrafter.optomech` (packaged parts, `raycrafter/optomech/data/*.json.gz`),
`scripts/make_optomech.py` (makes them from vendor STEP files), `scripts/optomech_check.py`,
`c.cage_cubes` (a cube on the bench: a live instrument), `c.cage_cube_drawing` (its cut and
the drawer's picture). The drawer, `g.optomech_browser`, is in gui's topic; its map is here. `PlacedCubeSection` is in `c.state`.
Tests: unit `test_optomech`, `test_cage_cubes`, `test_cage_cube_drawing`; gui
`test_optomech_drawer`.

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
  `with_round_openings` (for ZMX, #471), `cube_count`, `turned` (a quarter turn about the beam or the
  vertical, on to the next orientation the light can pass), `orientation_of`, `summary` (tag
  and list text), `add_section_surfaces` (a section's Optiland surfaces, for
  `c.optic_builder`).
- `c.cage_cube_drawing` (no Qt): `cut_on_bench_mm` -> `CubeCut` (rings, filled even-odd, and
  inked edges; the part behind the mirror's plane is the cut through the reflected plane,
  reflected back, so it lines up with the unfolded path), `section_cut` (the whole cut, on the
  front section; None on the others); for the drawer `picture_faces` (painter-ordered
  triangles, cut faces and inked creases and silhouettes, of the half behind the side view's
  plane; back faces first, under all, since the vendor STEP solids are open), `picture_bounds_mm`, `light_path_mm`, `optic_corners_mm`, `optic_in_view_mm`;
  `edge_polylines_mm` (sharp edges chained), `placed_body` (mesh and edges on the bench, for
  the 3D views).
- Elsewhere: `c.scene.cube_object` (kind `MOUNT`: the whole body, faint, edges inked, placed on
  its entry leg), `r.ray_diagram_figures.draw_cube_cut`, `r.report_linked.cube_row_values`
  (one table row per cube), `r.viewer_3d` layer "Mounts".
- `g.optomech_browser`: `OptomechBrowser` (in its own `CatalogueDrawer`, share
  `DRAWER_SHARE`; a `g.drawer_page.DrawerPage`): part list by cage, `CubePicture` (3D) and `CutPicture` (the side view's
  cut), "holds" drop-down, thickness (room kept), turn medallions; emits `cube_chosen(inputs)`,
  which `ToolActions.on_cube_chosen` makes the ghost of (tool `ADD_CAGE_CUBE`, C) or, with Move
  and a cube selected, hands to `InstrumentActions.change_selected_cube` (thickness steps
  merge into one undo step). Selecting a cube opens the drawer on it
  (`InstrumentActions.show_cube_in_drawer`, `show_inputs`, quiet; the drawer keeps a file's
  exact thickness while its box shows it rounded); its context-bar page has no input boxes
  (Rob, 261220: may change).
- `g.lens_shapes.CubeSectionShape`: the cut in the side view, brass with wavy-line engraving (`lens_shapes.engraving_brush`; the report draws the same waves).
- `c.state.PlacedCubeSection`: part, entry_face, roll, holder, turned, from_mm/to_mm of its
  channel; one flat air surface at its front and per opening plane, and one at its back if a
  medium follows (`cage_cubes.add_section_surfaces`). Bends nothing
  (`bends_nothing`); never the stop or back aperture; file type `cube_section`
  (`c.project_elements`).

## Rules and pitfalls
- A DFM cube may hold nothing (the C4W's empty bores are measured; a DFM's holder is part of
  its body and its optic is not in the file): `load_part` gives such a part `EMPTY` channels equal
  to its straight `OPTIC` ones (`_channels_with_no_optic`), as for a dichroic that passes the light.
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
  and optic change only through its inputs, so the user edits one thing. It is a
  `single_part` kind (`c.instruments.single_part_indices`): one bench-list row, one name tag,
  no gap labels inside it, Delete removes it whole, it cannot be detached, and its sections
  are left out of the footprint list.
- A section's first Optiland surface is a plain one at its front; its opening planes follow
  at their depths. Every element's first surface must be at its z: other code counts on it. Sections keep no
  clearance from their neighbours (`gaps.closest_sag_difference_mm`): a curved lens may reach
  into a bore, and a tilted dichroic sits between sections.
- The bore limits the light (Rob, 261220): each part's `bore_mm` (in its packaged file, set
  in `scripts/make_optomech.py`) is the narrowest anything in it clips. Each half of a path
  has its port's bore (its narrowest full ring, `RING_MM`); between them the floor runs
  straight from one to the other (`_bore_floor_mm`). Openings below the floor (the holder,
  the C4W's clip, the DFM05T1 insert) are widened to it, and the optic is traced at least as
  large as the bore needs at 45° (drawn at its real size, `optic_mm`).
- Opening planes are traced on every drag (each ~0.35 ms): `channel_planes` bins a channel
  into at most `BIN_COUNT` planes, each as narrow as the narrowest opening in its bin, then
  `_needed_planes` keeps the fewest (a shortest path) such that every plane left out is no
  narrower than the line between its kept neighbours (a straight ray's distance from the axis
  is convex along it). Every path keeps 2–6 (a test holds it there).
- A passing dichroic is a round plate (#425), N-BK7 with
  `windows.DICHROIC_COATING` (generic AR, 0.5 % a face at every wavelength: a dichroic is
  coated for what it passes; Rob, 261220; not offered for windows). It shifts the beam
  sideways by about a third of its thickness, which the bore behind it may clip.
- Surfaces are traced in list order, so a tilted dichroic that crosses opening planes makes a
  ray step back to them: `analysis._skip_planes_out_of_order` keeps those steps out of the
  drawn paths. The openings still clip where the ray's line meets their plane, which near the
  plate is off the light by up to its sideways shift.
- Inside a cube is air: a section's surfaces carry no medium; one behind the cube begins at
  the back section's own exit surface (`PlacedCubeSection.has_exit_surface`).
- A cube is one part to agents too: `OpticalModel.delete_element` on any of its elements
  removes it whole, `labels.set_label` names the cube (`instruments.rename_single_part`), and
  refusals never suggest Detach.
- ZMX files hold each opening as the largest round aperture inside it (`with_round_openings`, #471);
  they come back as plain apertures. A source plane on the entry face (the cube behind it, the
  beams bent at the face) is written exactly, but comes back in air: an aperture on the source
  plane is in front of it on the bench, so no medium can end there (#549). STEP files leave cube bodies out, as planned (mounts come from the vendor's file in CAD;
  the CAD decision log). Both say so.

## Log
In `log/optomech.md`.
