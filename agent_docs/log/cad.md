# cad log

Decisions behind `cad.md` (format: README "Maintaining these docs").

### 261129 STEP through OpenCascade, as an optional extra (#115)
D: write STEP with `cadquery-ocp-novtk`, used directly, in an optional `raycrafter[cad]`. Rob's
choice.
W: mounts and clash checks (#117, #119) need a CAD kernel anyway, so our own writer would mean two
code paths. build123d and CadQuery pull in many more packages. Required dependency rejected: size.

### 261129 No edge flats or chamfers on exported lenses (#115)
D: spherical surfaces run to the clear diameter, joined by a cylinder. Rob's choice.
W: the Thorlabs catalogue gives no flat or chamfer sizes; estimating them would invent dimensions.

### 261129 No mounts: mechanics are designed downstream (#117)
D: no lens mounts or clash check; the STEP export of lenses and rays is all RaCr gives CAD.
Rob's decision. Exception: cage cubes the light passes through (#450), read from vendor STEP
files once, offline, and clipped as real openings.
W: mounting is done downstream in CAD, from the exported file; bench edits already keep lenses
from overlapping, so a clash check had nothing to find. Cubes are different: the light goes
through them, so their bores clip it, and building them from apertures was needless work.
A cube's body is still left out of STEP files, as every mount is: the export holds the optics,
and the user takes the cube from the vendor's own STEP file (Rob, 261220).

### 261209 Export STEP offers to install the CAD library (#329)
D: `raycrafter[cad]` stays optional (~225 MB installed). Without it File > Export STEP asks (`g.cad_install`) and
runs `uv tool install --force "raycrafter[cad]"` (or pip) via `updates.run_and_restart`: close, install, reopen.
W: reinstalling the tool with the extra keeps it across `uv tool upgrade`; `uv pip install` into the tool venv
would be dropped by the next upgrade. `uvx` and development checkouts get the command to type. Not run on Windows.
