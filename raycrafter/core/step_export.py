"""Export a design as a STEP file, for CAD tools (#115, #116, #119).

``export_step`` writes one STEP assembly holding the mounts and a solid for each glass element
of each lens:
its two surfaces, exact (not triangles), turned about the optical axis out to the clear
diameter, and the cylindrical edge between them. A lens of one element is a part named by its
part number; a cemented or air-spaced lens is a sub-assembly of its glass elements.

Coordinates are the bench's, in mm: z along the optical axis, y up in the side view. Each
lens has its own origin at its front vertex, placed at the lens's z.

A mount with a STEP file is written as that file's shape, placed by its mating frame; any
other as its simple envelope with its bores cut out (``mount_state.wall_sections``).

On request each field's rays are written too, in the field's colour, one part per field: the
central ray and rings of rays about it across the beam, traced in 3D. Each ray is a thin
solid rod (RAY_DIAMETER_MM across), as many viewers do not draw bare lines. A ray ends where
it is blocked.

Not modelled: edge flats and chamfers, which the catalogue does not give, so the surfaces run
to the full diameter. Paraxial lenses (no thickness) and apertures are left out, and
``StepExport.left_out`` says so.

The CAD kernel (OpenCascade) is an optional extra, ``pip install "raycrafter[cad]"``. It is
imported only when a file is written, as only ``raycrafter.core.step_kernel`` imports it. It
has no Qt code.
"""

from __future__ import annotations

import importlib
import importlib.util
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType

from raycrafter import palette
from raycrafter.core.analysis import trace_ray_bundles
from raycrafter.core.field_colours import field_colours
from raycrafter.core.mount_state import (
    Mount,
    MountShape,
    frame_rotation,
    mount_front_z,
    wall_sections,
)
from raycrafter.core.plot_geometry import field_name
from raycrafter.core.prescription import glass_elements
from raycrafter.core.scene import ray_lines
from raycrafter.core.state import OpticalState, PlacedAperture, PlacedLens

STEP_SUFFIXES = (".step", ".stp")
ASSEMBLY_NAME = "RayCrafter design"
GLASS_OPACITY = 0.5  # CAD tools show the glass this opaque, so that rays show through it
MOUNT_OPACITY = 0.45  # and mounts this opaque, so that what they hold shows
MAX_RAY_RINGS = 6  # 127 rays for each field
RAY_DIAMETER_MM = 0.2  # how thick each ray's rod is: visible, and thin beside the optics
INSTALL_MESSAGE = (
    'STEP export needs the optional CAD library. Install it with: pip install "raycrafter[cad]"'
)


class StepExportError(ValueError):
    """The design cannot be exported as STEP; the message says why."""


@dataclass(frozen=True)
class StepExport:
    """What an export wrote.

    Attributes
    ----------
    file_path : Path
        The file written.
    solid_count : int
        The number of glass solids in it.
    left_out : list of str
        Anything on the bench that is not in the file, one sentence each.
    ray_count : int
        The number of rays in it.
    mount_count : int
        The number of mounts in it.
    """

    file_path: Path
    solid_count: int
    left_out: list[str] = field(default_factory=list)
    ray_count: int = 0
    mount_count: int = 0


@dataclass(frozen=True)
class Body:
    """One lens or mount as the CAD library's shapes.

    Attributes
    ----------
    name : str
        Unique among the bodies of the design.
    z_mm : float
        Where its own origin stands on the axis.
    shapes : list of (str, shape)
        Its named solids, relative to that origin.
    is_mount : bool
        True for a mount, False for a lens.
    colour : str
        Hex colour.
    """

    name: str
    z_mm: float
    shapes: list
    is_mount: bool
    colour: str


def rays_per_field(ray_rings: int) -> int:
    """The number of rays each field has with this many rings about its central ray."""
    return 0 if ray_rings == 0 else 1 + 3 * ray_rings * (ray_rings + 1)


def step_available() -> bool:
    """True if the optional CAD library is installed."""
    return importlib.util.find_spec("OCP") is not None


def export_step(state: OpticalState, file_path: str | Path, ray_rings: int = 0) -> StepExport:
    """Write the lenses and mounts on the bench, and if asked the rays, to a STEP file.

    Parameters
    ----------
    state : OpticalState
        The bench.
    file_path : str or Path
        The file to write; ``.step`` is added to a name with no extension. An existing file
        is replaced only once the new one has been written.
    ray_rings : int
        0 for no rays; otherwise each field gets its central ray and this many rings of rays
        about it (``rays_per_field``), up to MAX_RAY_RINGS.

    Returns
    -------
    StepExport
        The file written, what it holds, and what was left out.

    Raises
    ------
    StepExportError
        If the CAD library is not installed, there is no lens with glass and no mount, a
        lens cannot be made into a solid, a mount's STEP file cannot be read,
        ``ray_rings`` is out of range, or the file cannot be written.
    """
    if not 0 <= ray_rings <= MAX_RAY_RINGS:
        raise StepExportError(f"The number of ray rings must be from 0 to {MAX_RAY_RINGS}.")
    if not state.mounts and all(
        not isinstance(element, PlacedLens) or element.is_paraxial for element in state.elements
    ):
        raise StepExportError("There is no lens with glass in it, and no mount, to export.")
    kernel = load_kernel()

    target = Path(file_path)
    if not target.suffix:
        target = target.with_suffix(STEP_SUFFIXES[0])

    bodies, mount_notes = design_bodies(kernel, state)
    parts = [
        kernel.Part(
            body.name,
            body.colour,
            body.shapes,
            body.z_mm,
            opacity=MOUNT_OPACITY if body.is_mount else GLASS_OPACITY,
        )
        for body in bodies
    ]
    solid_count = sum(len(body.shapes) for body in bodies if not body.is_mount)
    mount_count = sum(body.is_mount for body in bodies)

    ray_count = 0
    if ray_rings:
        ray_parts, ray_count = _ray_parts(kernel, state, ray_rings)
        parts += ray_parts

    try:
        kernel.write_assembly(ASSEMBLY_NAME, parts, target)
    except OSError as error:
        raise StepExportError(f"Could not write {target}: {error}") from error
    return StepExport(target, solid_count, _left_out(state) + mount_notes, ray_count, mount_count)


def design_bodies(kernel: ModuleType, state: OpticalState) -> tuple[list[Body], list[str]]:
    """Every lens with glass and every mount as shapes, and notes on any shape that had to
    be simplified.

    Raises
    ------
    StepExportError
        If a lens cannot be made into a solid, or a mount's STEP file cannot be read.
    """
    lenses = [
        element
        for element in state.elements
        if isinstance(element, PlacedLens) and not element.is_paraxial
    ]
    names = _unique_names([lens.name for lens in lenses] + [mount.name for mount in state.mounts])
    bodies = []
    for name, lens in zip(names, lenses):
        colour = palette.LENS if lens.assembly_id is None else palette.ASSEMBLY
        solids = _lens_solids(kernel, name, lens)
        bodies.append(Body(name, lens.z, solids, False, colour))
    notes = []
    for name, mount in zip(names[len(lenses) :], state.mounts):
        shape, note = _mount_shape(kernel, name, mount)
        front_z = mount_front_z(mount, state.elements)
        bodies.append(Body(name, front_z, [(name, shape)], True, palette.MOUNT))
        if note:
            notes.append(note)
    return bodies, notes


def load_kernel() -> ModuleType:
    """``raycrafter.core.step_kernel``, which imports the CAD library (slow the first time).

    Raises
    ------
    StepExportError
        If the library is not installed or cannot be loaded.
    """
    if not step_available():
        raise StepExportError(INSTALL_MESSAGE)
    try:
        return importlib.import_module("raycrafter.core.step_kernel")
    except ImportError as error:  # installed, but e.g. a system library it needs is missing
        raise StepExportError(f"The CAD library could not be loaded: {error}") from error


def _ray_parts(kernel: ModuleType, state: OpticalState, ray_rings: int) -> tuple[list, int]:
    """One part of rods for each field that gets any light through, and how many rays."""
    colours = field_colours(state)
    parts = []
    ray_count = 0
    for index, paths in enumerate(trace_ray_bundles(state, ray_rings)):
        lines = ray_lines(paths)
        if not lines:
            continue
        name = f"{field_name(index)} rays"
        shape = kernel.rods(list(lines), RAY_DIAMETER_MM)
        parts.append(kernel.Part(name, colours[index], [(name, shape)]))
        ray_count += len(lines)
    return parts, ray_count


def _unique_names(names: list[str]) -> list[str]:
    """The names, numbered where several are the same: "LA1509 (2)"."""
    totals = Counter(names)
    seen: Counter = Counter()
    unique = []
    for name in names:
        seen[name] += 1
        number = f" ({seen[name]})" if totals[name] > 1 else ""
        unique.append(name + number)
    return unique


def _lens_solids(kernel: ModuleType, name: str, lens: PlacedLens) -> list:
    """(name, solid) for each glass element, with the lens's front vertex at z = 0."""
    elements = glass_elements(lens.surfaces_in_use())
    solids = []
    for number, element in enumerate(elements, start=1):
        solid_name = name
        if len(elements) > 1:
            solid_name = f"{name} element {number} ({element.material})"
        try:
            solid = kernel.glass_solid(
                element.front_radius,
                element.front_z,
                element.back_radius,
                element.back_z,
                lens.semi_aperture,
            )
        except kernel.SolidError as error:
            raise StepExportError(f"{name} cannot be made into a solid: {error}") from error
        solids.append((solid_name, solid))
    return solids


def _mount_shape(kernel: ModuleType, name: str, mount: Mount) -> tuple[object, str | None]:
    """A mount's shape with its front face at z = 0, and a note if it is not its STEP file's."""
    note = None
    if mount.step_file is not None:
        assert mount.frame is not None  # checked by mounts.check_mount
        if Path(mount.step_file).is_file():
            try:
                shape = kernel.read_step(Path(mount.step_file))
            except OSError as error:
                raise StepExportError(f"{name}: {error}") from error
            return kernel.moved(shape, frame_rotation(mount.frame), mount.frame.origin_mm), note
        note = (
            f"{name}: its STEP file {mount.step_file} was not found, so its simple shape was used."
        )
    openings = [
        (section.start_mm, section.end_mm, section.inner_diameter_mm)
        for section in wall_sections(mount)
    ]
    square = mount.shape == MountShape.SQUARE
    return kernel.mount_solid(square, mount.outer_size_mm, mount.length_mm, openings), note


def _left_out(state: OpticalState) -> list[str]:
    """One sentence for each kind of thing on the bench that the file does not hold."""
    paraxial = [
        element.name
        for element in state.elements
        if isinstance(element, PlacedLens) and element.is_paraxial
    ]
    aperture_count = sum(isinstance(element, PlacedAperture) for element in state.elements)
    notes = []
    if paraxial:
        notes.append(f"Paraxial lenses have no glass, so were left out: {', '.join(paraxial)}.")
    if aperture_count:
        notes.append(f"Apertures were left out ({aperture_count}).")
    if state.detector is not None:
        notes.append("The detector was left out.")
    return notes
