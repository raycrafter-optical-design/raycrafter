# cad: STEP files for CAD tools (milestone MUI5)

## Scope
`c.step_export` `c.step_kernel`. GUI end: File > Export STEP (`g.file_actions`, gui.md);
`Bench.save_step` and the `save_step` agent tool (scripting.md).
Tests: unit `test_step_export`; the layers' tests in `test_api`, `test_mcp_tools`, gui
`test_files`.

## Map
- `c.step_export`: `export_step(state, path, ray_rings)` -> `StepExport` (file, solid and ray
  counts, `left_out` notes); what goes in the file and how parts are named; `step_available`, `StepExportError`.
  No OCP import. OM wrapper: `save_step`.
- `c.step_kernel`: the only importer of OCP: `glass_solid` (profile revolved about z, exact
  surfaces, validity checked), `polylines` (rays), `write_assembly` (XDE document: names, colours, see-through).
- Glass pieces of a lens: `glass_elements` in `c.prescription`, shared with `c.scene`.

## Dependency
The optional extra `raycrafter[cad]` = `cadquery-ocp-novtk` (OpenCascade bindings, ~60 MB download, ~220 MB
installed, first import ~10 s, later ~0.4 s). Also in the `dev` extra, so tests need it.

## Rules and pitfalls
- Nothing but `c.step_kernel` imports OCP, and only `c.step_export` loads it, on first use. A
  base install must start and run without it.
- OpenCascade prints to stdout unless its printers are silenced (`write_assembly` does): stdout
  is the MCP server's channel.
- OCP names: static methods have an _s suffix; its collections count from 1.
- Coordinates are the bench's (z = optical axis). Each lens part's origin is its front vertex.
- Rays: lines from `trace_ray_bundles`, cut where blocked (`ray_lines` in `c.scene`).
- Not exported: paraxial lenses, apertures, detector. Not modelled: flats, chamfers; the
  clear diameter is used even where the ZMX data gives a larger mechanical one.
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
