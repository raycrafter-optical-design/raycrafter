"""Export a design as a STEP file, for CAD tools (#115, #116).

``export_step`` writes one STEP assembly holding a solid for each glass element of each lens:
its two surfaces (not triangles) turned about the optical axis, each out to its clear diameter
(the narrower one flat from there to the wider), and the cylindrical edge between them. Spheres
and flats are exact; a conic or aspheric surface is a smooth curve through points of its
profile, within far less than a wavelength. A lens of one element is a part named by its part
number; a cemented or air-spaced lens is a sub-assembly of its glass elements. A cylindrical or
rectangular lens (#365, #475) is the glass between its exact faces cut to its outline (its
rectangle, or its circle), turned about its axis as on the bench.

Coordinates are the bench's, in mm: z along the optical axis, y up in the side view. Each
lens has its own origin at its front vertex, placed at the lens's z. With fold mirrors (#155)
the file is in space, not along the straight path the design is kept as: each lens stands where
``raycrafter.core.fold_path`` puts its leg of the path, with its axis along the leg. The leg's
own axes may be left-handed, a reflection, which a placed solid cannot be; a lens is symmetric
about its axis, so it is placed by the rotation with the same axis. Each fold mirror is a named
solid plate (``MIRROR_THICKNESS_MM`` thick, behind its face) built where it stands, and the rays
bend at the mirrors. A curved mirror is a solid with its real curved face (#385), as the 3D view
draws it: a solid of revolution on its axis, or an off-axis parabola's cut-out of its parent.

On request each field's rays are written too, in the field's colour, one part per field: the
central ray and rings of rays about it across the beam, traced in 3D. Each ray is a thin
solid rod (RAY_DIAMETER_MM across), as many viewers do not draw bare lines. A ray ends where
it is blocked.

Not modelled: edge flats and chamfers, which the catalogue does not give, so the surfaces run
to the full diameter. Paraxial lenses (no thickness), apertures, obstructions and the detector are
left out, and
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

import numpy as np

from raycrafter import palette
from raycrafter.core import cage_cubes, fold_path, off_axis_parabola
from raycrafter.core.analysis import trace_ray_bundles
from raycrafter.core.field_colours import field_colours
from raycrafter.core.fold_mirrors import face_axes, face_sag_mm
from raycrafter.core.plate_tilt import rotation_xy
from raycrafter.core.plot_geometry import field_name
from raycrafter.core.prescription import LensSurface, glass_elements
from raycrafter.core.return_pass import return_of
from raycrafter.core.scene import MIRROR_THICKNESS_MM, ray_lines, rays_in_space
from raycrafter.core.state import (
    MirrorShape,
    OpticalState,
    PlacedAperture,
    PlacedLens,
    PlacedMirror,
    PlacedObstruction,
)

STEP_SUFFIXES = (".step", ".stp")
ASSEMBLY_NAME = "RayCrafter design"
GLASS_OPACITY = 0.5  # CAD tools show the glass this opaque, so that rays show through it
MAX_RAY_RINGS = 6  # 127 rays for each field
RAY_DIAMETER_MM = 0.2  # how thick each ray's rod is: visible, and thin beside the optics
INSTALL_MESSAGE = (
    "STEP export needs the optional CAD library. Install it with: "
    'pip install "raycrafter[cad]" (with uv: uv tool install --force "raycrafter[cad]"), '
    "then restart RayCrafter."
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
    mirror_count : int
        The number of mirrors in it, flat and curved.
    """

    file_path: Path
    solid_count: int
    left_out: list[str] = field(default_factory=list)
    ray_count: int = 0
    mirror_count: int = 0


def rays_per_field(ray_rings: int) -> int:
    """The number of rays each field has with this many rings about its central ray."""
    return 0 if ray_rings == 0 else 1 + 3 * ray_rings * (ray_rings + 1)


def step_available() -> bool:
    """True if the optional CAD library is installed."""
    return importlib.util.find_spec("OCP") is not None


def export_step(state: OpticalState, file_path: str | Path, ray_rings: int = 0) -> StepExport:
    """Write the lenses on the bench, and if asked the rays, to a STEP file.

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
        The file written, how many solids it holds, and what was left out.

    Raises
    ------
    StepExportError
        If the CAD library is not installed, there is neither a lens with glass nor a mirror
        to export, a lens or mirror cannot be made into a solid, ``ray_rings`` is out of
        range, or the file cannot be written.
    """
    if not 0 <= ray_rings <= MAX_RAY_RINGS:
        raise StepExportError(f"The number of ray rings must be from 0 to {MAX_RAY_RINGS}.")
    # A part the light meets again on its way back (#588) is one part: written once
    once = [each for i, each in enumerate(state.elements) if return_of(state, i) is None]
    lenses = [element for element in once if isinstance(element, PlacedLens)]
    # A black box has no known glass to draw
    solid_lenses = [lens for lens in lenses if not (lens.is_paraxial or lens.is_black_box)]
    if not solid_lenses and not any(
        isinstance(element, PlacedMirror) for element in state.elements
    ):
        raise StepExportError("There is no lens with glass in it, and no mirror, to export.")
    kernel = _load_kernel()

    target = Path(file_path)
    if not target.suffix:
        target = target.with_suffix(STEP_SUFFIXES[0])

    legs_list = fold_path.legs(state)
    mirrors_before = 0  # the order of the elements, not their z, says which leg each is on
    leg_of = {}
    for element in state.elements:
        leg_of[id(element)] = mirrors_before
        mirrors_before += fold_path.folds_path(element)

    parts = []
    solid_count = 0
    for name, lens in zip(_unique_names(solid_lenses), solid_lenses):
        if lens.cube is not None:
            prisms = _cube_prisms(kernel, legs_list, leg_of[id(lens)], lens, name)
            parts.append(kernel.Part(name, palette.LENS, prisms, opacity=GLASS_OPACITY))
            solid_count += len(prisms)
            continue
        solids = _lens_solids(kernel, name, lens)
        colour = palette.LENS if lens.assembly_id is None else palette.ASSEMBLY
        origin, rotation = _lens_placement(legs_list, leg_of[id(lens)], lens.z)
        if lens.is_tilted:  # a flat plate (#425), turned about its centre
            origin, rotation = _tilted_placement(legs_list, leg_of[id(lens)], lens)
        if _is_shaped(lens):  # turned about its axis (#475), as in space after the leg's frame
            flip = np.diag([1.0, np.sign(np.linalg.det(legs_list[leg_of[id(lens)]].frame)), 1.0])
            rotation = rotation @ flip @ _own_turn_about_axis(lens.rotation_deg) @ flip
        parts.append(kernel.Part(name, colour, solids, origin, rotation, opacity=GLASS_OPACITY))
        solid_count += len(solids)

    mirrors = [element for element in once if isinstance(element, PlacedMirror)]
    for name, mirror in zip(_unique_names(mirrors), mirrors):
        leg = leg_of[id(mirror)]
        if mirror.is_off_axis:
            parts.append(_off_axis_mirror_part(kernel, legs_list, leg, mirror, name))
        elif mirror.is_curved:
            parts.append(_curved_mirror_part(kernel, legs_list, leg, mirror, name))
        else:
            shape = _mirror_plate(kernel, legs_list, leg, mirror)
            parts.append(kernel.Part(name, palette.MIRROR, [(name, shape)]))

    ray_count = 0
    if ray_rings:
        ray_parts, ray_count = _ray_parts(kernel, state, legs_list, ray_rings)
        parts += ray_parts

    try:
        kernel.write_assembly(ASSEMBLY_NAME, parts, target)
    except OSError as error:
        raise StepExportError(f"Could not write {target}: {error}") from error
    return StepExport(target, solid_count, _left_out(state), ray_count, len(mirrors))


def _lens_placement(
    legs_list: list[fold_path.Leg], leg: int, front_vertex_z: float
) -> tuple[tuple[float, float, float], np.ndarray]:
    """Where a lens's front vertex is in space and how its axes are turned there.

    The rotation (determinant +1) has the lens's axis along the leg's. The leg's own axes can
    be left-handed (after an odd number of mirrors): turning the y axis over then makes the
    frame a proper rotation, and that changes nothing for a lens, which is symmetric about
    its axis.
    """
    vertex = fold_path.to_space(legs_list, 0.0, 0.0, front_vertex_z, leg=leg)
    frame = legs_list[leg].frame
    handedness = np.sign(np.linalg.det(frame))
    return (float(vertex[0]), float(vertex[1]), float(vertex[2])), frame @ np.diag(
        [1.0, handedness, 1.0]
    )


def _tilted_placement(
    legs_list: list[fold_path.Leg], leg: int, plate: PlacedLens
) -> tuple[tuple[float, float, float], np.ndarray]:
    """Where a tilted plate's front vertex is in space and how its axes are turned there: as
    ``_lens_placement``, then tilted about its centre. A rectangle's turn about the axis is
    added by the caller, as for an untilted one (``_is_shaped``)."""
    half_mm = 0.5 * plate.thickness
    centre = np.array(fold_path.to_space(legs_list, 0.0, 0.0, plate.z + half_mm, leg=leg))
    frame = legs_list[leg].frame
    turned = frame @ rotation_xy(plate.tilt_x_deg, plate.tilt_y_deg)
    origin = centre + turned @ np.array([0.0, 0.0, -half_mm])
    handedness = np.sign(np.linalg.det(frame))
    rotation = turned @ np.diag([1.0, handedness, 1.0])
    return (float(origin[0]), float(origin[1]), float(origin[2])), rotation


def _cube_prisms(
    kernel: ModuleType, legs_list: list[fold_path.Leg], leg: int, cube: PlacedLens, name: str
) -> list:
    """A beam splitter cube (#592) as the two right-angle prisms it is made of, in space, named;
    they meet at its diagonal. It is placed on the leg in front of it."""
    assert cube.cube is not None
    half_mm = 0.5 * cube.thickness
    turn = np.radians(cube.cube.turn_deg)
    towards = np.round([np.cos(turn), np.sin(turn), 0.0])  # one of the four sides, exactly
    across = np.array([-towards[1], towards[0], 0.0])
    frame = legs_list[leg].frame
    middle = np.array(fold_path.to_space(legs_list, 0.0, 0.0, cube.z + half_mm, leg=leg))
    side = middle - half_mm * (frame @ across)
    # Corners as (towards the side the light is turned to, along the light) from the middle
    entry = half_mm * np.array([(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0)])
    far = half_mm * np.array([(-1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)])
    return [
        (
            f"{name} prism {number}",
            kernel.polygon_plate(
                side, frame @ towards, frame[:, 2], corners, frame @ across, 2.0 * half_mm
            ),
        )
        for number, corners in enumerate((entry, far), start=1)
    ]


def _mirror_plate(
    kernel: ModuleType, legs_list: list[fold_path.Leg], leg: int, mirror: PlacedMirror
):
    """A fold mirror as a solid plate in space, on the leg in front of it (see ``plate``)."""
    across, along, back = (legs_list[leg].frame @ face_axes(mirror)).T
    centre = np.array(fold_path.to_space(legs_list, 0.0, 0.0, mirror.z, leg=leg))
    centre = centre - mirror.offset_mm * along  # an offset face (``PlacedMirror.offset_mm``)
    if mirror.shape == MirrorShape.POLYGON:  # its corners are from the axis point (#451)
        return kernel.polygon_plate(
            centre, across, along, mirror.outline_mm or (), back, MIRROR_THICKNESS_MM
        )
    return kernel.plate(
        centre,
        across,
        along,
        mirror.half_width_mm,
        mirror.half_length_mm,
        mirror.shape == MirrorShape.RECTANGLE,
        back,
        MIRROR_THICKNESS_MM,
    )


def _curved_mirror_part(
    kernel: ModuleType,
    legs_list: list[fold_path.Leg],
    leg: int,
    mirror: PlacedMirror,
    name: str,
):
    """A curved mirror centred on the axis (#385) as a solid of revolution, on the leg in
    front of it: its real face, as the 3D view draws it (``scene``), a round edge and a flat
    back MIRROR_THICKNESS_MM behind the face's furthest point. Placed by its vertex as a lens
    is (``_lens_placement``): it is symmetric about its axis."""
    assert mirror.radius_mm is not None
    radius_mm = mirror.half_width_mm
    # The real face as the incoming light sees it: a concave mirror curves back towards it.
    face = LensSurface(-mirror.radius_mm, 0.0, "air", conic=mirror.conic)
    rim_z = -float(face_sag_mm(mirror, radius_mm))
    back_z = max(rim_z, 0.0) + MIRROR_THICKNESS_MM
    try:
        solid = kernel.mirror_solid(face, back_z, radius_mm)
    except kernel.SolidError as error:
        raise StepExportError(f"{name} cannot be made into a solid: {error}") from error
    origin, rotation = _lens_placement(legs_list, leg, mirror.z)
    return kernel.Part(name, palette.MIRROR, [(name, solid)], origin, rotation)


def _off_axis_mirror_part(
    kernel: ModuleType,
    legs_list: list[fold_path.Leg],
    leg: int,
    mirror: PlacedMirror,
    name: str,
):
    """An off-axis parabola (#376, #385) as its true cut-out, as the 3D view draws it
    (``scene``): the parent paraboloid inside the round cylinder about the axis point along
    the parent's axis, and a flat back across that axis MIRROR_THICKNESS_MM behind the face's
    point nearest the parent's vertex.

    The solid is made in the parent's axes and placed by them. A left-handed leg would make
    that a reflection, which a placed solid cannot be; the parent is symmetric about its axis,
    so the solid is made with the cut-out mirrored across the parent's x-z plane and placed by
    the rotation that turns it back."""
    frame = off_axis_parabola.parent_frame(mirror)
    lowest_z, highest_z = off_axis_parabola.face_depth_range_mm(mirror)
    back_z = highest_z + MIRROR_THICKNESS_MM
    lowest_z -= MIRROR_THICKNESS_MM  # below the whole face, for the cut
    # The parent's own axes (rows of ``frame.axes``, in local axes) in space.
    rotation = legs_list[leg].frame @ frame.axes.T
    handedness = float(np.sign(np.linalg.det(rotation)))
    rotation = rotation @ np.diag([1.0, handedness, 1.0])
    centre = frame.hit_point
    face = LensSurface(-2.0 * frame.focal_length_mm, 0.0, "air", conic=-1.0)
    try:
        solid = kernel.off_axis_mirror_solid(
            face,
            (float(centre[0]), handedness * float(centre[1])),
            mirror.half_width_mm,
            lowest_z,
            back_z,
        )
    except kernel.SolidError as error:
        raise StepExportError(f"{name} cannot be made into a solid: {error}") from error
    vertex = frame.vertex + np.array([0.0, 0.0, mirror.z])  # the parent's vertex, path axes
    origin = fold_path.to_space(legs_list, vertex[0], vertex[1], vertex[2], leg=leg)
    return kernel.Part(
        name,
        palette.MIRROR,
        [(name, solid)],
        tuple(float(value) for value in origin),
        rotation,
    )


def _ray_parts(
    kernel: ModuleType, state: OpticalState, legs_list: list[fold_path.Leg], ray_rings: int
) -> tuple[list, int]:
    """One part of rods for each field that gets any light through, and how many rays."""
    colours = field_colours(state)
    parts = []
    ray_count = 0
    for index, paths in enumerate(trace_ray_bundles(state, ray_rings)):
        lines = ray_lines(rays_in_space(state, legs_list, paths))
        if not lines:
            continue
        name = f"{field_name(index)} rays"
        shape = kernel.rods(list(lines), RAY_DIAMETER_MM)
        parts.append(kernel.Part(name, colours[index], [(name, shape)]))
        ray_count += len(lines)
    return parts, ray_count


def _load_kernel() -> ModuleType:
    """``raycrafter.core.step_kernel``, which imports the CAD library (slow the first time)."""
    if not step_available():
        raise StepExportError(INSTALL_MESSAGE)
    try:
        return importlib.import_module("raycrafter.core.step_kernel")
    except ImportError as error:  # installed, but e.g. a system library it needs is missing
        raise StepExportError(f"The CAD library could not be loaded: {error}") from error


def _unique_names(elements: list[PlacedLens] | list[PlacedMirror]) -> list[str]:
    """Each element's name, numbered where the bench has several of the same: "LA1509 (2)"."""
    totals = Counter(element.name for element in elements)
    seen: Counter = Counter()
    names = []
    for element in elements:
        seen[element.name] += 1
        number = f" ({seen[element.name]})" if totals[element.name] > 1 else ""
        names.append(element.name + number)
    return names


def _lens_solids(kernel: ModuleType, name: str, lens: PlacedLens) -> list:
    """(name, solid) for each glass element, with the lens's front vertex at z = 0, at the lens's
    outside size (#145)."""
    lens = lens.whole_glass()
    elements = glass_elements(lens.surfaces_in_use(), lens.semi_aperture)
    solids = []
    for number, element in enumerate(elements, start=1):
        solid_name = name
        if len(elements) > 1:
            solid_name = f"{name} element {number} ({element.material})"
        try:
            if _is_shaped(lens):  # in its own axes, as made; turned by its placement
                half_width, half_height = (
                    (0.5 * lens.rectangle_mm[0], 0.5 * lens.rectangle_mm[1])
                    if lens.rectangle_mm is not None
                    else (lens.semi_aperture, lens.semi_aperture)  # as the 3D view's outline
                )
                solid = kernel.shaped_glass_solid(
                    element.front,
                    element.front_z,
                    element.back,
                    element.back_z,
                    half_width,
                    half_height,
                    lens.rectangle_mm is not None,
                )
            else:
                solid = kernel.glass_solid(
                    element.front,
                    element.front_z,
                    element.back,
                    element.back_z,
                    element.front_semi_aperture_mm,
                    element.back_semi_aperture_mm,
                )
        except kernel.SolidError as error:
            raise StepExportError(f"{name} cannot be made into a solid: {error}") from error
        solids.append((solid_name, solid))
    return solids


def _is_shaped(lens: PlacedLens) -> bool:
    """True for a cylindrical or rectangular lens (#365): not a solid of revolution, so made by
    ``step_kernel.shaped_glass_solid`` and turned about its axis by ``rotation_deg``."""
    return lens.is_cylindrical or lens.rectangle_mm is not None


def _own_turn_about_axis(rotation_deg: float) -> np.ndarray:
    """The rotation about z by ``rotation_deg`` (from +x towards +y): a lens's own axes in
    those of its leg, as the 3D view turns a shaped lens (``scene``). On a left-handed leg the
    placement also turns the lens's y over (``_lens_placement``): as a cylinder or a rectangle
    is symmetric in its own y, the turn is put between the two flips of y, so that it is the
    same turn in space as in the 3D view."""
    turn = np.radians(rotation_deg)
    cosine, sine = np.cos(turn), np.sin(turn)
    return np.array([[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]])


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
        notes.append(
            f"Paraxial lenses and datasheet objectives have no glass, so were left out: "
            f"{', '.join(paraxial)}."
        )
    if aperture_count:
        notes.append(f"Apertures were left out ({aperture_count}).")
    obstruction_count = sum(isinstance(element, PlacedObstruction) for element in state.elements)
    if obstruction_count:
        notes.append(f"Obstructions were left out ({obstruction_count}).")
    if cube_count := cage_cubes.cube_count(state):
        notes.append(f"Cage cubes' bodies were left out ({cube_count}); their optics are in.")
    if state.detector is not None:
        named = state.detector.part_number
        what = f"The detector ({named}) and its housing were" if named else "The detector was"
        notes.append(f"{what} left out.")
    return notes
