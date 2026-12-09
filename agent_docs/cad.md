# cad: STEP files for CAD tools (milestone MUI5)

## Scope
`c.step_export` `c.step_kernel`. GUI end: File > Export STEP (`g.file_actions`, gui.md);
`Bench.save_step` and the `save_step` agent tool (scripting.md).
Tests: unit `test_step_export`; the layers' tests in `test_api`, `test_mcp_tools`, gui
`test_files`.

## Map
- `c.step_export`: `export_step(state, path, ray_rings)` -> `StepExport` (file, solid and ray
  and mirror counts, `left_out` notes); what goes in the file and how parts are named;
  `step_available`, `StepExportError`.
  No OCP import. OM wrapper: `save_step`.
- `c.step_kernel`: the only importer of OCP: `glass_solid` (profile revolved about z; spheres
  and flats exact, conics and aspheres a spline through `ASPHERE_PROFILE_POINTS`; validity
  checked), `rods` (rays), `plate` (fold mirror), `write_assembly` (XDE document: names, colours, see-through).
- Glass pieces of a lens: `glass_elements` in `c.prescription`, shared with `c.scene`.

## Dependency
The optional extra `raycrafter[cad]` = `cadquery-ocp-novtk` (OpenCascade bindings, ~60 MB download, ~220 MB
installed, first import ~10 s, later ~0.4 s). Also in the `dev` extra, so tests need it.

## Rules and pitfalls
- Nothing but `c.step_kernel` imports OCP, and only `c.step_export` loads it, on
  first use. A
  base install must start and run without it.
- OpenCascade prints to stdout unless its printers are silenced (`write_assembly` does): stdout
  is the MCP server's channel.
- OCP names: static methods have an _s suffix; its collections count from 1.
- Coordinates are the bench's (z = optical axis); with fold mirrors they are space, as in
  `c.scene` (leg by element order, `c.fold_path`). Each lens part's origin is its front vertex,
  placed by `Part.origin_mm` + `Part.rotation`: OCC refuses a reflection, and a left-handed leg
  is one, so a lens gets the proper rotation with the same z axis (`_lens_placement`: y turned
  over; a lens is symmetric about its axis). Mirrors are named solid plates built directly in
  space (`plate`, `MIRROR_THICKNESS_MM` of `c.scene`, behind the face), named by `mirror.name`.
  Rays use `rays_in_space`: they bend on the faces.
- Rays: from `trace_ray_bundles`, cut where blocked (`ray_lines` in `c.scene`), written as
  solid cylinders (`rods`, `RAY_DIAMETER_MM`): online viewers drew nothing for bare STEP lines.
- No mounts or other mechanics: they are designed downstream, in CAD (see the log).
- Not exported: paraxial lenses, apertures (a design's stop too), detector (`left_out`). Not modelled:
  catalogue flats and chamfers; the clear diameter is used even where the ZMX data gives a larger
  mechanical one. Faces with their own clear diameters end flat at the wider one (#146).
- Exported solids are checked in tests by reading the file back (volume, z limits, names).
  Measure volumes with adaptive integration: OCP's default is 0.03% out on a spline surface.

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

### 261129 No mounts: mechanics are designed downstream (#117)
D: removed mounts, their clipping bores, vendor STEP import and the clash check. The STEP export
of lenses and rays stays. Rob's decision. The project format is 9 again: format 10 files (only
from `dev`) are not read. Rob's choice.
W: mounting is done downstream in CAD, from the exported file. Without mounts the clash check had
nothing to find, as bench edits keep lenses from overlapping.
X: 261129 A mount has its own z and may follow a lens.

### 261209 Export STEP offers to install the CAD library (#329)
D: `raycrafter[cad]` stays optional (~225 MB installed). Without it File > Export STEP asks (`g.cad_install`) and
runs `uv tool install --force "raycrafter[cad]"` (or pip) via `updates.run_and_restart`: close, install, reopen.
W: reinstalling the tool with the extra keeps it across `uv tool upgrade`; `uv pip install` into the tool venv
would be dropped by the next upgrade. `uvx` and development checkouts get the command to type. Not run on Windows.
