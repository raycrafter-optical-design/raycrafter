# cad: mounts, and STEP files for CAD tools (milestone MUI5)

## Scope
`c.step_export` `c.step_kernel` `c.mount_state` `c.mounts` `c.mount_files` `c.mount_import`
`c.clashes`. GUI end: File > Export STEP (`g.file_actions`), `g.mount_panel` and
`g.mount_graphics` (gui.md);
`Bench.save_step` and the `save_step` agent tool (scripting.md).
Tests: unit `test_step_export` `test_mounts` `test_step_mounts`; the layers' tests in `test_api`, `test_mcp_tools`, gui
`test_files` `test_mounts`.

## Map
- `c.mount_state`: data of a mount (`Mount`, `Bore`, `MatingFrame`, `MountShape`),
  `mount_front_z`, `wall_sections` (shape for drawing and solids). Imported by `c.state`.
- `c.mounts`: edits as functions of OS (`add_mount` `move_mount` `change_mount` `follow_lens`
  `release_lens`, `check_mount`); OM has one-line wrappers.
- `c.mount_files`: mount JSON (`mount_to_dict`, used by `c.project_file`), `GENERIC_MOUNTS`,
  the user's saved definitions (`save_definition`, `available_mounts`).
- `c.mount_import`: `mount_from_step` proposes frame, envelope and bores from a STEP file's
  cylindrical holes.
- `c.clashes`: `find_clashes` -> `ClashReport`: common volume of every pair of `Body`s above
  `CLASH_VOLUME_MM3`; contact is not a clash.
- `c.step_export`: `design_bodies` (lens and mount shapes, shared with `c.clashes`),
  `load_kernel`, `export_step(state, path, ray_rings)` -> `StepExport` (file, counts,
  `left_out` notes); what goes in the file and how parts are named; `step_available`, `StepExportError`.
  No OCP import. OM wrapper: `save_step`.
- `c.step_kernel`: the only importer of OCP: `glass_solid` (profile revolved about z, exact
  surfaces, validity checked), `mount_solid`, `read_step`, `moved`, `cylinders`,
  `common_volume`, `rods` (rays), `write_assembly` (XDE document: names, colours, see-through).
- Glass pieces of a lens: `glass_elements` in `c.prescription`, shared with `c.scene`.

## Dependency
The optional extra `raycrafter[cad]` = `cadquery-ocp-novtk` (OpenCascade bindings, ~60 MB download, ~220 MB
installed, first import ~10 s, later ~0.4 s). Also in the `dev` extra, so tests need it.

- Views: `mount_outline` (`c.plot_geometry`; report, side view) and `mount_object`
  (`c.scene`; 3D) draw the simple envelope; a STEP file's own shape is never drawn.

## Rules and pitfalls
- A mount is not an element: it takes no part in order, gaps or locks and may overlap anything.
- Following: the lens and the mount share an `anchor_id`; the position is computed
  (`mount_front_z`), never synced. Anything that removes or replaces a lens calls
  `release_lens` or passes the id on (`c.replacement`, `c.plossl`; user parts clear it).
- Bores and light: each end of a bore is a flat aperture surface (`OS.bore_surfaces`). Two ends
  suffice for a straight bore, as rays between surfaces are straight. An end within a lens adds
  no surface: it narrows the nearer lens face (`OS.clear_semi_apertures`).
- So the optical system has surfaces that belong to no element: build and number it only from
  `OS.surface_sequence`, `OS.surface_range` and `OS.first_surface_z`.
- Ship no vendor STEP files or vendor mount sizes: generic mounts have round numbers.
- Nothing but `c.step_kernel` imports OCP, and only `load_kernel` loads it, on first use. A
  base install must start and run without it.
- OpenCascade prints to stdout unless its printers are silenced (`write_assembly` does): stdout
  is the MCP server's channel.
- OCP names: static methods have an _s suffix; its collections count from 1.
- Coordinates are the bench's (z = optical axis). Each lens part's origin is its front vertex.
- Rays: from `trace_ray_bundles`, cut where blocked (`ray_lines` in `c.scene`), written as
  solid cylinders (`rods`, `RAY_DIAMETER_MM`): online viewers drew nothing for bare STEP lines.
- Not exported: paraxial lenses, apertures, detector. Not modelled: flats, chamfers; the
  clear diameter is used even where the ZMX data gives a larger mechanical one.
- A vendor file is used whole: its own names and colours are not kept in the export.
- Exported solids are checked in tests by reading the file back (volume, z limits, names).

## Log

### 261129 STEP through OpenCascade, as an optional extra (#115)
D: write STEP with `cadquery-ocp-novtk`, used directly, in an optional `raycrafter[cad]`. Rob's
choice.
W: mounts and clash checks (#117, #119) need a CAD kernel anyway, so our own writer would mean two
code paths. build123d and CadQuery pull in many more packages. Required dependency rejected: size.

### 261129 No edge flats or chamfers on exported lenses (#115)
D: spherical surfaces run to the clear diameter, joined by a cylinder. Rob's choice.
W: the Thorlabs catalogue gives no flat or chamfer sizes; estimating them would invent dimensions.

### 261129 A mount has its own z and may follow a lens (#117)
D: mounts are a list of their own in OS, not elements; each stands at its own z and can follow
a lens, keeping its distance from it. Rob's choice.
W: mounts surround lenses, so cannot take part in the elements' order. Cubes and long tubes need
to stand alone. "Always on a lens" rejected.
