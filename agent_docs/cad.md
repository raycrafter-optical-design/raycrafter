# cad: STEP files for CAD tools (milestone MUI5)

## Scope
`c.step_export` `c.step_kernel`. GUI end: File > Export STEP (`g.file_actions`, gui.md);
`Bench.save_step` and the `save_step` agent tool (scripting.md).
Tests: unit `test_step_export` (curved mirrors: volume from the face formula, real rays' hits on the solid); the layers' tests in `test_api`, `test_mcp_tools`, gui
`test_files`.

## Map
- `c.step_export`: `export_step(state, path, ray_rings)` -> `StepExport` (file, solid and ray
  and mirror counts, `left_out` notes); what goes in the file and how parts are named;
  lenses at their outside size (`PlacedLens.whole_glass`, #145);
  `step_available`, `StepExportError`.
  No OCP import. OM wrapper: `save_step`.
- A beam splitter cube (#592) is two glass prisms that meet at the diagonal (`_cube_prisms`), each a `polygon_plate` in space.
- `c.step_kernel`: the only importer of OCP: `glass_solid` (profile revolved about z; spheres
  and flats exact, conics and aspheres a spline through `ASPHERE_PROFILE_POINTS`; validity
  checked), `rods` (rays), `plate` (fold mirror), `polygon_plate` (a polygon face, #451), `mirror_solid` (a centred curved mirror, via
  `glass_solid`), `off_axis_mirror_solid` (parent solid cut by a cylinder, #385),
  `shaped_glass_solid` (a cylindrical or rectangular lens's element, #475: the region behind
  the front face and in front of the back face, each its exact profile revolved about z, or for a
  cylinder face drawn across y and pushed along x, cut to the outline box or round cylinder),
  `write_assembly` (XDE document: names, colours, see-through).
- Glass pieces of a lens: `glass_elements` in `c.prescription`, shared with `c.scene`.

## Dependency
The optional extra `raycrafter[cad]` = `cadquery-ocp-novtk` (OpenCascade bindings, ~60 MB download, ~220 MB
installed, first import ~10 s, later ~0.4 s). Also in the `dev` extra, so tests need it.

## Rules and pitfalls
- Nothing but `c.step_kernel` imports OCP, and only `c.step_export` loads it, on
  first use. Outside the package, `scripts/make_optomech.py` imports it too: it reads
  vendor STEP files offline (optomech.md). A base install must start and run without it.
- OpenCascade prints to stdout unless its printers are silenced (`write_assembly` does): stdout
  is the MCP server's channel.
- OCP names: static methods have an _s suffix; its collections count from 1.
- Coordinates are the bench's (z = optical axis); with fold mirrors they are space, as in
  `c.scene` (leg by element order, `c.fold_path`). Each lens part's origin is its front vertex,
  placed by `Part.origin_mm` + `Part.rotation`: OCC refuses a reflection, and a left-handed leg
  is one, so a lens gets the proper rotation with the same z axis (`_lens_placement`; a tilted plate,
  #425: `_tilted_placement`, tilted about its centre by `plate_tilt.rotation_xy`, a rectangle's turn added as for any shaped lens: y turned
  over; a lens is symmetric about its axis). A cylindrical or rectangular lens (#475) is made in
  its own axes and turned by `rotation_deg` in its placement, between the two turns of y over
  (`_own_turn_about_axis`), so that it stands as `c.scene` draws it (test: the 3D mesh lies on
  the solid, turned 30 deg after one and two folds). Mirrors are named solid plates built directly in
  space (`plate`, `MIRROR_THICKNESS_MM` of `c.scene`, behind the face, centred `offset_mm` back along the
  tilt for an offset face), named by `mirror.name`.
  A curved mirror (#385) is a solid with its real face, as `c.scene` draws it (back
  `MIRROR_THICKNESS_MM` behind the furthest face point): centred, a lens-like solid placed by its
  vertex (`_curved_mirror_part`); an OAP, its parent's solid cut by the round cylinder along the
  parent axis, made in the parent's axes (`_off_axis_mirror_part`; a left-handed leg: the cut-out
  is made mirrored across the parent's x-z plane and placed by a proper rotation). A design of
  mirrors alone exports.
  Rays use `rays_in_space`: they bend on the faces.
- Rays: from `trace_ray_bundles`, cut where blocked (`ray_lines` in `c.scene`), written as
  solid cylinders (`rods`, `RAY_DIAMETER_MM`): online viewers drew nothing for bare STEP lines.
- No mounts or other mechanics: they are designed downstream, in CAD (see the log). Exception:
  the cage cubes of #450, read offline from vendor STEP files.
- Not exported: paraxial lenses, apertures (a design's stop too), detector (`left_out`). Not modelled:
  catalogue flats and chamfers; the clear diameter is used even where the ZMX data gives a larger
  mechanical one. Faces with their own clear diameters end flat at the wider one (#146); a
  shaped lens's faces run to its outline, as in `c.scene`.
- Exported solids are checked in tests by reading the file back (volume, z limits, names).
  Measure volumes with adaptive integration: OCP's default is 0.03% out on a spline surface.

## Log
In `log/cad.md`: read it only before changing or reversing a decision; add new entries there.
