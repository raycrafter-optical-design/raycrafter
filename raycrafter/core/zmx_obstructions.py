"""Obstructions (#374) in Zemax files, both ways.

Zemax gives a surface one aperture; three of its kinds block the middle of the beam and let the
rest through, as an obstruction's body does: a circular obscuration (``OBSC r_min r_max``,
which blocks between the two radii), an elliptical one (``ELOB x_half y_half``) and a
rectangular one (``SQOB x_half y_half``), each decentred by ``OBDC x y``. An obstruction is
written as one of them on its flat surface in air (``write_obscurations``), and an obscuration
on a flat surface in air is read back as an obstruction (``obstructions_from_air``).

Spider vanes have no simple equivalent: Zemax's spider is an aperture of its own (one per
surface, so it would need a second surface), with its own rules for the arms' directions. They
are left out of the file, and ``zmx_left_out`` says so; an imported obstruction has none.

It has no Qt code.
"""

from __future__ import annotations

from dataclasses import dataclass

from raycrafter.core.obstructions import make_obstruction
from raycrafter.core.placement import Z_TOLERANCE_MM
from raycrafter.core.state import ObstructionShape, OpticalState, PlacedObstruction

# The keyword of each body shape in a ZMX file.
KEYWORDS = {
    ObstructionShape.ROUND: "OBSC",
    ObstructionShape.ELLIPSE: "ELOB",
    ObstructionShape.RECTANGLE: "SQOB",
}
SHAPES = {keyword: shape for shape, keyword in KEYWORDS.items()}


@dataclass(frozen=True)
class ZmxObscuration:
    """An obscuration a file gives a surface (``SurfaceExtras.obscuration``).

    ``first`` and ``second`` are the keyword's two numbers: for ``OBSC`` the inner and outer
    radius of the blocked ring, for ``ELOB`` and ``SQOB`` the half-widths in x and y (mm).
    ``centre_x_mm`` and ``centre_y_mm`` are the surface's aperture decentre (``OBDC``).
    """

    keyword: str
    first: float
    second: float
    centre_x_mm: float = 0.0
    centre_y_mm: float = 0.0


# ------------------------------------------------------------------------------- export


def write_obscurations(lines: list[str], state: OpticalState) -> list[str]:
    """Give each obstruction's surface its obscuration (and decentre), in the lines Optiland
    wrote (surfaces numbered as the optic's).

    ``state`` is the bench without its fold mirrors (``zmx_fold_export.without_fold_mirrors``),
    whose surfaces the lines follow. An obstruction with no body has its surface (for its
    vanes, which the file leaves out) but no aperture.
    """
    blocks = _surface_blocks(lines)
    surface_number = 0
    for element in state.elements:
        surface_number += element.surface_count
        if not (isinstance(element, PlacedObstruction) and element.surface_count):
            continue
        if not element.has_body:
            continue
        # The first block is the file's header, so block n + 1 is surface n.
        block = blocks[surface_number + 1]
        block += _aperture_lines(element)
    return [line for block in blocks for line in block]


def _aperture_lines(obstruction: PlacedObstruction) -> list[str]:
    """The obscuration of one obstruction's body, and its decentre if it has one."""
    keyword = KEYWORDS[obstruction.shape]
    if obstruction.shape == ObstructionShape.ROUND:
        numbers = (0.0, 0.5 * obstruction.diameter_mm)
    else:
        numbers = (obstruction.half_width_mm, obstruction.half_height_mm)
    lines = [f"  {keyword} {numbers[0]:.16E} {numbers[1]:.16E} 0"]
    if obstruction.centre_x_mm or obstruction.centre_y_mm:
        lines.append(f"  OBDC {obstruction.centre_x_mm:.16E} {obstruction.centre_y_mm:.16E}")
    return lines


def has_vanes(state: OpticalState) -> bool:
    """True if an obstruction on the bench has spider vanes, which a ZMX file leaves out."""
    return any(
        isinstance(element, PlacedObstruction) and element.has_vanes for element in state.elements
    )


def _surface_blocks(lines: list[str]) -> list[list[str]]:
    """The lines split before every ``SURF``: the header first, then one block per surface."""
    starts = [0] + [number for number, line in enumerate(lines) if line.startswith("SURF ")]
    ends = starts[1:] + [len(lines)]
    return [lines[start:end] for start, end in zip(starts, ends)]


# ------------------------------------------------------------------------------- import


def read_obscuration(words: list[str], current: ZmxObscuration | None) -> ZmxObscuration | None:
    """The obscuration after one line of a surface's block (its words), given what the lines
    before it gave: an ``OBSC``, ``ELOB`` or ``SQOB`` line sets it, ``OBDC`` decentres it."""
    keyword = words[0]
    if keyword in SHAPES and len(words) > 2:
        centre = (0.0, 0.0) if current is None else (current.centre_x_mm, current.centre_y_mm)
        return ZmxObscuration(keyword, float(words[1]), float(words[2]), *centre)
    if keyword == "OBDC" and len(words) > 2:
        x_mm, y_mm = float(words[1]), float(words[2])
        if current is None:  # a decentre given first: kept for an obscuration after it
            return ZmxObscuration("", 0.0, 0.0, x_mm, y_mm)
        return ZmxObscuration(current.keyword, current.first, current.second, x_mm, y_mm)
    return current


def obstruction_of(obscuration: ZmxObscuration, z_mm: float) -> PlacedObstruction | str:
    """The obstruction (with no vanes) an obscuration is, at ``z_mm``; or, if it cannot be one,
    why not (as "has ...")."""
    centre = {"centre_x_mm": obscuration.centre_x_mm, "centre_y_mm": obscuration.centre_y_mm}
    if obscuration.keyword == "OBSC":
        if obscuration.first > 0.0:
            return (
                f"has a circular obscuration that blocks a ring from {obscuration.first:g} to "
                f"{obscuration.second:g} mm, not a disc"
            )
        settings: dict[str, object] = {"diameter_mm": 2.0 * obscuration.second}
    else:
        settings = {
            "shape": SHAPES[obscuration.keyword],
            "width_mm": 2.0 * obscuration.first,
            "height_mm": 2.0 * obscuration.second,
        }
    try:
        return make_obstruction(z_mm, vane_count=0, **settings, **centre)
    except ValueError as error:
        return f"has an obscuration RayCrafter cannot hold ({error})"


def obstructions_from_air(
    air_apertures: list,
    surface_z: list[float],
    source_z: float,
    finite_object: bool,
    notes: list[str],
) -> list[tuple[PlacedObstruction, int]]:
    """Make an obstruction of each obscuration the file has on a surface in air, and tell the
    user; take those surfaces out of ``air_apertures`` (``zmx_import_surfaces.AirAperture``),
    so that ``zmx_import_apertures.apertures_from_air`` does not see them.

    Each is returned with its surface's number (in what Optiland read), to be put among the
    lenses in path order. Beams are traced back from the source plane through what is in front
    of it, so an obscuration there (a telescope's secondary, in front of its primary) is kept;
    with a finite object (``finite_object``) one at or in front of the object plane is left out
    with a note, as is one that cannot be an obstruction.
    """
    made = []
    # An OBDC alone decentres the surface's clear aperture, not an obscuration.
    for air in [air for air in air_apertures if air.obscuration and air.obscuration.keyword]:
        air_apertures.remove(air)
        label = f' ("{air.comment}")' if air.comment else ""
        name = f"Surface {air.file_number}{label}"
        z_mm = surface_z[air.surface_number]
        obstruction = obstruction_of(air.obscuration, z_mm)
        if isinstance(obstruction, str):
            notes.append(f"{name} {obstruction}, so it was left out.")
        elif finite_object and z_mm <= source_z + Z_TOLERANCE_MM:
            notes.append(
                f"{name} has an obscuration at or in front of the object plane, so it was left out."
            )
        else:
            obstruction.label = air.comment
            made.append((obstruction, air.surface_number))
            notes.append(
                f"{name} has an obscuration: it was imported as an obstruction with no "
                "spider vanes."
            )
    return made
