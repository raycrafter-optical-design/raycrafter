"""Obstructions (#374) in Zemax files, both ways.

Zemax gives a surface one aperture; three of its kinds block the middle of the beam and let the
rest through, as an obstruction's body does: a circular obscuration (``OBSC r_min r_max``,
which blocks between the two radii), an elliptical one (``ELOB x_half y_half``) and a
rectangular one (``SQOB x_half y_half``), each decentred by ``OBDC x y``. An obstruction is
written as one of them on its flat surface in air (``write_obscurations``), and an obscuration
on a flat surface in air is read back as an obstruction (``obstructions_from_air``).

Spider vanes are Zemax's spider (``SPID width arms pickup``, #393): arms of the full width
given, half-lines from the centre (``OBDC`` moves it), equally spaced, the first along the
surface's local +x, with no hub and no outer end. That is RayCrafter's vanes exactly, but
for their direction: Zemax turns a spider only with coordinate breaks, so the vanes are
written only where their first is at a multiple of 360 / n degrees from +x (``writes_vanes``;
the default 4 vanes at 45 degrees are not, and ``zmx_left_out`` says so). A spider is an
aperture of its own, so with a body it goes on a second surface at the same place, put in
last (``separate_spiders``). The geometry was pinned down with single rays traced in
OpticStudio (optiland/optiland#1014; Optiland reads ``SPID`` from its release after 0.6.3).
A spider on a flat surface in air is read back as vanes, joined to an obscuration at the same
place and centre.

It has no Qt code.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from raycrafter.core.obstructions import MAX_VANE_COUNT, make_obstruction
from raycrafter.core.placement import Z_TOLERANCE_MM
from raycrafter.core.state import ObstructionShape, OpticalState, PlacedObstruction

# The keyword of each body shape in a ZMX file.
KEYWORDS = {
    ObstructionShape.ROUND: "OBSC",
    ObstructionShape.ELLIPSE: "ELOB",
    ObstructionShape.RECTANGLE: "SQOB",
}
SHAPES = {keyword: shape for shape, keyword in KEYWORDS.items()}
SPIDER = "SPID"  # Zemax's spider: SPID width arms pickup
ANGLE_TOLERANCE_DEG = 1e-9  # vanes this close to Zemax's directions are written as its spider


@dataclass(frozen=True)
class ZmxObscuration:
    """An obscuration a file gives a surface (``SurfaceExtras.obscuration``).

    ``first`` and ``second`` are the keyword's two numbers: for ``OBSC`` the inner and outer
    radius of the blocked ring, for ``ELOB`` and ``SQOB`` the half-widths in x and y (mm), for
    ``SPID`` the arms' full width (mm) and their number.
    ``centre_x_mm`` and ``centre_y_mm`` are the surface's aperture decentre (``OBDC``).
    """

    keyword: str
    first: float
    second: float
    centre_x_mm: float = 0.0
    centre_y_mm: float = 0.0


# ------------------------------------------------------------------------------- export


def write_obscurations(lines: list[str], state: OpticalState) -> list[str]:
    """Give each obstruction's surface its obscuration (and decentre), and its spider where the
    file can hold its vanes (``writes_vanes``), in the lines Optiland wrote (surfaces numbered
    as the optic's).

    ``state`` is the bench without its fold mirrors (``zmx_fold_export.without_fold_mirrors``),
    whose surfaces the lines follow. A surface given both is split in two by
    ``separate_spiders``, once the surfaces no longer need to match the optic's. An obstruction
    with no body and vanes the file cannot hold has its surface but no aperture.
    """
    blocks = _surface_blocks(lines)
    surface_number = 0
    for element in state.elements:
        surface_number += element.surface_count
        if not (isinstance(element, PlacedObstruction) and element.surface_count):
            continue
        # The first block is the file's header, so block n + 1 is surface n.
        block = blocks[surface_number + 1]
        if element.has_body:
            block += _aperture_lines(element)
        if writes_vanes(element):
            block.append(
                f"  {SPIDER} {element.vane_width_mm:.16E} {float(element.vane_count):.1f} 0"
            )
            if not element.has_body:
                block += _decentre_lines(element)
    return [line for block in blocks for line in block]


def writes_vanes(obstruction: PlacedObstruction) -> bool:
    """True if the obstruction has vanes a ZMX file holds as Zemax's spider: the first at a
    multiple of 360 / n degrees from +x, where Zemax's arms are (see the module docstring)."""
    if not obstruction.has_vanes:
        return False
    step_deg = 360.0 / obstruction.vane_count
    off_deg = obstruction.vane_angle_deg % step_deg
    return min(off_deg, step_deg - off_deg) <= ANGLE_TOLERANCE_DEG


def separate_spiders(lines: list[str]) -> list[str]:
    """Put each spider that shares a surface with an obscuration on a surface of its own, right
    behind it (Zemax gives a surface one aperture), and renumber the surfaces.

    The body's surface keeps the distance 0 to the spider's, which takes the distance on, its
    comment (with " spider") and decentre, but not the stop. For the file's last step but the
    scanners' (``zmx_scanner.write_scanners`` numbers its surfaces itself): no other line of
    the text refers to a surface by its number.
    """
    blocks = _surface_blocks(lines)
    header, surfaces = blocks[0], blocks[1:]
    written: list[list[str]] = []
    for block in surfaces:
        keywords = {line.split()[0] for line in block[1:] if line.split()}
        if SPIDER not in keywords or not keywords & set(SHAPES):
            written.append(block)
            continue
        body, spider = [], []
        for line in block:
            word = line.split()[0] if line.split() else ""
            if word == "DISZ":
                body.append("  DISZ 0")
                spider.append(line)
                continue
            if word != SPIDER:
                body.append(line)
            if word == "COMM":
                spider.append(f"{line.rstrip()} spider")
            elif word not in (*SHAPES, "STOP"):
                spider.append(line)
        if not any(line.split()[:1] == ["COMM"] for line in spider):
            spider.insert(1, "  COMM spider")
        written += [body, spider]
    if len(written) == len(surfaces):
        return lines
    numbered = [[f"SURF {number}", *block[1:]] for number, block in enumerate(written)]
    return header + [line for block in numbered for line in block]


def _aperture_lines(obstruction: PlacedObstruction) -> list[str]:
    """The obscuration of one obstruction's body, and its decentre if it has one."""
    keyword = KEYWORDS[obstruction.shape]
    if obstruction.shape == ObstructionShape.ROUND:
        numbers = (0.0, 0.5 * obstruction.diameter_mm)
    else:
        numbers = (obstruction.half_width_mm, obstruction.half_height_mm)
    return [f"  {keyword} {numbers[0]:.16E} {numbers[1]:.16E} 0", *_decentre_lines(obstruction)]


def _decentre_lines(obstruction: PlacedObstruction) -> list[str]:
    """The aperture decentre (``OBDC``) of an obstruction off the axis; none on it."""
    if obstruction.centre_x_mm or obstruction.centre_y_mm:
        return [f"  OBDC {obstruction.centre_x_mm:.16E} {obstruction.centre_y_mm:.16E}"]
    return []


def vanes_left_out(state: OpticalState) -> bool:
    """True if an obstruction on the bench has spider vanes a ZMX file cannot hold
    (``writes_vanes``)."""
    return any(
        isinstance(element, PlacedObstruction) and element.has_vanes and not writes_vanes(element)
        for element in state.elements
    )


def _surface_blocks(lines: list[str]) -> list[list[str]]:
    """The lines split before every ``SURF``: the header first, then one block per surface."""
    starts = [0] + [number for number, line in enumerate(lines) if line.startswith("SURF ")]
    ends = starts[1:] + [len(lines)]
    return [lines[start:end] for start, end in zip(starts, ends)]


# ------------------------------------------------------------------------------- import


def read_obscuration(words: list[str], current: ZmxObscuration | None) -> ZmxObscuration | None:
    """The obscuration after one line of a surface's block (its words), given what the lines
    before it gave: an ``OBSC``, ``ELOB``, ``SQOB`` or ``SPID`` line sets it, ``OBDC``
    decentres it."""
    keyword = words[0]
    if keyword in (*SHAPES, SPIDER) and len(words) > 2:
        centre = (0.0, 0.0) if current is None else (current.centre_x_mm, current.centre_y_mm)
        return ZmxObscuration(keyword, float(words[1]), float(words[2]), *centre)
    if keyword == "OBDC" and len(words) > 2:
        x_mm, y_mm = float(words[1]), float(words[2])
        if current is None:  # a decentre given first: kept for an obscuration after it
            return ZmxObscuration("", 0.0, 0.0, x_mm, y_mm)
        return ZmxObscuration(current.keyword, current.first, current.second, x_mm, y_mm)
    return current


def obstruction_of(obscuration: ZmxObscuration, z_mm: float) -> PlacedObstruction | str:
    """The obstruction an obscuration is, at ``z_mm`` (a body with no vanes, or a spider's vanes
    with no body); or, if it cannot be one, why not (as "has ...")."""
    centre = {"centre_x_mm": obscuration.centre_x_mm, "centre_y_mm": obscuration.centre_y_mm}
    if obscuration.keyword == SPIDER:
        arms = obscuration.second
        if not (arms.is_integer() and 1 <= arms <= MAX_VANE_COUNT):
            return f"has a spider of {arms:g} arms (RayCrafter holds 1 to {MAX_VANE_COUNT})"
        settings: dict[str, object] = {
            "diameter_mm": 0.0,
            "vane_count": int(arms),
            "vane_width_mm": obscuration.first,
            "vane_angle_deg": 0.0,
        }
        try:
            return make_obstruction(z_mm, **settings, **centre)
        except ValueError as error:
            return f"has a spider RayCrafter cannot hold ({error})"
    if obscuration.keyword == "OBSC":
        if obscuration.first > 0.0:
            return (
                f"has a circular obscuration that blocks a ring from {obscuration.first:g} to "
                f"{obscuration.second:g} mm, not a disc"
            )
        settings = {"diameter_mm": 2.0 * obscuration.second}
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
    where: str = "",
) -> list[tuple[PlacedObstruction, int]]:
    """Make an obstruction of each obscuration or spider the file has on a surface in air, and
    tell the user; take those surfaces out of ``air_apertures``
    (``zmx_import_surfaces.AirAperture``), so that ``zmx_import_apertures.apertures_from_air``
    does not see them.

    Each is returned with its surface's number (in what Optiland read), to be put among the
    lenses in path order. A spider at the place and centre of an obscuration (as
    ``separate_spiders`` writes them) becomes that obstruction's vanes. Beams are traced back
    from the source plane through what is in front of it, so an obscuration there (a
    telescope's secondary, in front of its primary) is kept; with a finite object
    (``finite_object``) one at or in front of the object plane is left out with a note, as is
    one that cannot be an obstruction. ``where`` is added to each note on one made, e.g. where
    it stands.
    """
    made: list[tuple[PlacedObstruction, int, str]] = []
    # An OBDC alone decentres the surface's clear aperture, not an obscuration.
    for air in [air for air in air_apertures if air.obscuration and air.obscuration.keyword]:
        air_apertures.remove(air)
        label = f' ("{air.comment}")' if air.comment else ""
        name = f"Surface {air.file_number}{label}"
        z_mm = surface_z[air.surface_number]
        what = "a spider" if air.obscuration.keyword == SPIDER else "an obscuration"
        obstruction = obstruction_of(air.obscuration, z_mm)
        if isinstance(obstruction, str):
            notes.append(f"{name} {obstruction}, so it was left out.")
        elif finite_object and z_mm <= source_z + Z_TOLERANCE_MM:
            notes.append(
                f"{name} has {what} at or in front of the object plane, so it was left out."
            )
        else:
            obstruction.label = air.comment
            made.append((obstruction, air.surface_number, name))
    made = _joined_spiders(made)
    notes += [f"{name} {_imported_as(obstruction)}{where}." for obstruction, _number, name in made]
    return [(obstruction, number) for obstruction, number, _name in made]


def _joined_spiders(
    made: list[tuple[PlacedObstruction, int, str]],
) -> list[tuple[PlacedObstruction, int, str]]:
    """Join each spider (vanes with no body) to a body at its place and centre: the body takes
    its vanes, and the spider is taken out of ``made``. Returns what is left, the names of
    joined surfaces together."""
    for spider in [each for each in made if not each[0].has_body]:
        body = next(
            (
                each
                for each in made
                if each[0].has_body
                and not each[0].has_vanes
                and abs(each[0].z - spider[0].z) <= Z_TOLERANCE_MM
                and each[0].centre_x_mm == spider[0].centre_x_mm
                and each[0].centre_y_mm == spider[0].centre_y_mm
            ),
            None,
        )
        if body is None:
            continue
        made.remove(spider)
        position = made.index(body)
        vanes = spider[0]
        made[position] = (
            replace(
                body[0],
                vane_count=vanes.vane_count,
                vane_width_mm=vanes.vane_width_mm,
                vane_angle_deg=vanes.vane_angle_deg,
            ),
            body[1],
            f"{body[2]}, with {spider[2][0].lower()}{spider[2][1:]} behind it,",
        )
    return made


def _imported_as(obstruction: PlacedObstruction) -> str:
    """What became of a file's obscuration or spider, as the end of a note."""
    vanes = "vane" if obstruction.vane_count == 1 else "vanes"
    spider = f"{obstruction.vane_count} spider {vanes} of {obstruction.vane_width_mm:g} mm"
    if not obstruction.has_body:
        return f"has a spider: it was imported as an obstruction of {spider} and no body"
    if obstruction.has_vanes:
        return (
            f"has an obscuration and a spider: they were imported as one obstruction with {spider}"
        )
    return "has an obscuration: it was imported as an obstruction with no spider vanes"
